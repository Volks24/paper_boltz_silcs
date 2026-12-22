"""Lectura de estructuras, superposicion prediccion -> cristal y extraccion de ligando/sondas."""
from itertools import permutations

import numpy as np
from Bio.Align import PairwiseAligner
from Bio.Data.IUPACData import protein_letters_3to1_extended as T3TO1
from Bio.PDB import MMCIFParser, PDBParser, Superimposer
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

PDB_PARSER = PDBParser(QUIET=True)
CIF_PARSER = MMCIFParser(QUIET=True)

# Mismos parametros que Scripts_Old/measure_probes.py
ALIGNER = PairwiseAligner()
ALIGNER.mode = "global"
ALIGNER.open_gap_score = -10
ALIGNER.extend_gap_score = -0.5
ALIGNER.match_score = 2
ALIGNER.mismatch_score = -1

# Residuos modificados frecuentes que cuentan como aminoacido.
EXTRA_AA = {"MSE": "M", "HID": "H", "HIE": "H", "HIP": "H", "SEP": "S", "TPO": "T", "PTR": "Y", "CSO": "C"}


def one_letter(resname):
    rn = resname.strip().upper()
    return EXTRA_AA.get(rn) or T3TO1.get(rn.capitalize())


def load_structure(path):
    path = str(path)
    parser = CIF_PARSER if path.endswith(".cif") else PDB_PARSER
    return parser.get_structure("s", path)[0]


def heavy_xyz(residue):
    return np.array([a.coord for a in residue if a.element != "H"], dtype=float)


def seq_ca(chain):
    """Secuencia de residuos presentes con CA y la lista de CA correspondiente."""
    seq, cas = [], []
    for res in chain:
        aa = one_letter(res.resname)
        if aa and "CA" in res:
            seq.append(aa)
            cas.append(res["CA"])
    return "".join(seq), cas


def superpose(ref_seq, ref_cas, mob_seq, mob_cas, min_aligned=10):
    """Alinea por secuencia y superpone los CA moviles sobre los de referencia.

    Igual que Scripts_Old/measure_probes.py: superposicion inicial con todos los
    pares alineados y hasta 5 rondas descartando pares con desviacion mayor a
    max(2 A, percentil 75), para que zonas flexibles no arrastren el ajuste.
    Devuelve dict con rot, tran, rmsd, n_aligned, identity; o None.
    """
    F, M, same = _aligned_pairs(ref_seq, ref_cas, mob_seq, mob_cas)
    if len(F) < min_aligned:
        return None
    return _fit_trimmed(F, M, same / len(F), min_aligned)


def _aligned_pairs(ref_seq, ref_cas, mob_seq, mob_cas):
    """Pares de CA (referencia, movil) del alineamiento global y cuantos son identicos."""
    aln = ALIGNER.align(ref_seq, mob_seq)[0]
    F, M, same = [], [], 0
    for (a0, a1), (b0, b1) in zip(aln.aligned[0], aln.aligned[1]):
        for k in range(a1 - a0):
            F.append(ref_cas[a0 + k])
            M.append(mob_cas[b0 + k])
            same += ref_seq[a0 + k] == mob_seq[b0 + k]
    return F, M, same


def superpose_chains(ref_chains, mob_chains, min_aligned=10, min_identity=0.9):
    """Superpone un complejo de varias cadenas: cada elemento es (secuencia, lista de CA).

    Boltz puede intercambiar cadenas de igual secuencia (homomeros), asi que se prueba cada
    asignacion cadena de referencia -> cadena predicha con identidad >= min_identity y se queda
    con la de menor RMSD antes del descarte. Devuelve lo mismo que superpose, o None.
    """
    if not ref_chains or len(ref_chains) > len(mob_chains):
        return None
    pairs = {}
    for i, (rs, rc) in enumerate(ref_chains):
        for j, (ms, mc) in enumerate(mob_chains):
            F, M, same = _aligned_pairs(rs, rc, ms, mc) if rs and ms else ([], [], 0)
            if F and same / len(F) >= min_identity:
                pairs[i, j] = (F, M, same)
    best = None
    for perm in permutations(range(len(mob_chains)), len(ref_chains)):
        if not all((i, j) in pairs for i, j in enumerate(perm)):
            continue
        F = [x for i, j in enumerate(perm) for x in pairs[i, j][0]]
        M = [x for i, j in enumerate(perm) for x in pairs[i, j][1]]
        if len(F) < min_aligned:
            continue
        sup = Superimposer()
        sup.set_atoms(F, M)
        if best is None or sup.rms < best[0]:
            best = (sup.rms, F, M, sum(pairs[i, j][2] for i, j in enumerate(perm)))
    if best is None:
        return None
    _, F, M, same = best
    return _fit_trimmed(F, M, same / len(F), min_aligned)


def _fit_trimmed(F, M, identity, min_aligned):
    """Ajuste con hasta 5 rondas de descarte (ver superpose)."""
    n_pairs = len(F)
    sup = Superimposer()
    sup.set_atoms(F, M)
    Fa = np.array([x.coord for x in F])
    Ma = np.array([x.coord for x in M])
    for _ in range(5):
        rot, tran = sup.rotran
        dev = np.linalg.norm(Ma @ rot + tran - Fa, axis=1)
        keep = dev < max(2.0, np.percentile(dev, 75))
        if keep.sum() < min_aligned or keep.all():
            break
        F = [x for x, k in zip(F, keep) if k]
        M = [x for x, k in zip(M, keep) if k]
        Fa, Ma = Fa[keep], Ma[keep]
        sup = Superimposer()
        sup.set_atoms(F, M)
    rot, tran = sup.rotran
    return dict(rot=rot, tran=tran, rmsd=float(sup.rms), n_core=len(F),
                n_aligned=n_pairs, identity=identity)


def _as_list(v):
    return v if isinstance(v, list) else [v]


def remediated_ligands(cif_path, resname, resseq):
    """Ligandos renombrados o partidos en la remediacion del PDB.

    Las tablas _pdbx_nonpoly_scheme y _pdbx_branch_scheme guardan el nombre original
    (auth_mon_id), p. ej. CFX -> 1QL, o sacarosa SUP -> GLC + F6P (entidad ramificada).
    Devuelve una lista de grupos; cada grupo es un set de claves (auth_chain, auth_seq,
    comp_id) que forman un ligando (todas las unidades de la misma label_asym).
    """
    d = MMCIF2Dict(str(cif_path))
    asyms = set()
    for pre in ("_pdbx_nonpoly_scheme", "_pdbx_branch_scheme"):
        if f"{pre}.auth_mon_id" not in d:
            continue
        mon = _as_list(d[f"{pre}.auth_mon_id"])
        nums = [_as_list(d.get(f"{pre}.{k}", [])) for k in ("pdb_seq_num", "auth_seq_num")]
        asym = _as_list(d[f"{pre}.asym_id"])
        for i, m in enumerate(mon):
            if m == resname and any(i < len(n) and n[i] == str(resseq) for n in nums):
                asyms.add(asym[i])
    if not asyms:
        return []
    groups = {a: set() for a in asyms}
    for la, ch, seq, comp in zip(d["_atom_site.label_asym_id"], d["_atom_site.auth_asym_id"],
                                 d["_atom_site.auth_seq_id"], d["_atom_site.label_comp_id"]):
        if la in groups:
            groups[la].add((ch, int(seq), comp))
    return [g for g in groups.values() if g]


def is_rnp(meta):
    """Filas del indice de Runs N' Poses: el ligando se identifica por cadena, no por resname + numero."""
    return isinstance(meta.get("rnp_lig"), str)


def _label_residues(model, cif_path, labels):
    """Residuos de cada label_asym_id pedido (Biopython numera con los ids auth)."""
    d = MMCIF2Dict(str(cif_path))
    keys = {la: set() for la in labels}
    for la, ch, seq, comp in zip(d["_atom_site.label_asym_id"], d["_atom_site.auth_asym_id"],
                                 d["_atom_site.auth_seq_id"], d["_atom_site.label_comp_id"]):
        if la in keys:
            keys[la].add((ch, int(seq), comp))
    return {la: [res for ch in model for res in ch if (ch.id, res.id[1], res.resname.strip()) in k]
            for la, k in keys.items()}


def rnp_reference(model, cif_path, meta):
    """Ligando y cadenas proteicas de un caso de Runs N' Poses.

    Los ids PLINDER son <instancia>.<label_asym_id>; la instancia es la copia dentro de la unidad
    biologica. El mmCIF trae solo la unidad asimetrica, asi que se usan las cadenas de la misma
    instancia que el ligando: entre ellas la geometria del cristal es valida sin aplicar simetria.
    Las de otra instancia se ignoran y se cuentan (n_other_instance).
    Devuelve (residuos del ligando, lista de cadenas = listas de residuos, nota, n_other_instance).
    """
    instance, label = meta["rnp_lig"].split(".", 1)
    prot = [c.split("=", 1)[1].split(".", 1) for c in meta["rnp_chains"].split()]
    same = [la for inst, la in prot if inst == instance]
    res = _label_residues(model, cif_path, [label] + same)
    lig = res[label]
    n_other = len(prot) - len(same)
    if not lig:
        return None, [], "not_found", n_other
    comps = {r.resname.strip() for r in lig}
    note = "exact" if comps == set(meta["lig_resname"].split("-")) else "remediated"
    chains = [[r for r in res[la] if one_letter(r.resname)] for la in same]
    return lig, [c for c in chains if c], note, n_other


def rnp_numbering(chains):
    """Numero de residuo para receptores de Interactions-search (una sola cadena de salida): el
    original si hay una cadena; si hay varias, correlativo para que no se repitan entre cadenas."""
    if len(chains) == 1:
        return {(r.get_parent().id, r.id): r.id[1] for r in chains[0]}
    residues = [r for c in chains for r in c]
    return {(r.get_parent().id, r.id): k for k, r in enumerate(residues, 1)}


def find_ligand(model, resname, resseq, prefer_chain, cif_path=None):
    """Busca el ligando cristalografico por resname + numero (auth).

    Orden: (1) coincidencia exacta; (2) nombre original en las tablas de remediacion
    del mmCIF; (3) mismo resname con otro numero. Entre varias copias, prioriza la
    cadena indicada en el nombre del caso y si no, la mas cercana a esa cadena proteica.
    Devuelve (lista de residuos, chain_id, nota) o (None, None, "not_found").
    """
    hits = [(ch.id, [res]) for ch in model for res in ch
            if res.resname.strip() == resname and res.id[1] == resseq]
    note = "exact"
    if not hits and cif_path is not None:
        note = "remediated"
        for keys in remediated_ligands(cif_path, resname, resseq):
            res_list = [res for ch in model for res in ch
                        if (ch.id, res.id[1], res.resname.strip()) in keys]
            if res_list:
                hits.append((res_list[0].get_parent().id, res_list))
    if not hits:
        note = "resname_only"
        hits = [(ch.id, [res]) for ch in model for res in ch if res.resname.strip() == resname]
    if not hits:
        return None, None, "not_found"
    for cid, res_list in hits:
        if cid == prefer_chain:
            return res_list, cid, note
    if prefer_chain in model:
        prot = np.array([a.coord for a in model[prefer_chain].get_atoms()])
        cid, res_list = min(hits, key=lambda h: min_dist(prot, ligand_xyz(h[1])))
    else:
        cid, res_list = hits[0]
    return res_list, cid, note + "_otherchain"


def ligand_xyz(res_list):
    return np.vstack([heavy_xyz(r) for r in res_list])


def site_residues(chain, lig_xyz, cutoff):
    """Residuos de la cadena con algun atomo pesado a <= cutoff de algun atomo del ligando."""
    out = []
    for res in chain:
        if not one_letter(res.resname):
            continue
        xyz = heavy_xyz(res)
        if len(xyz) and min_dist(xyz, lig_xyz) <= cutoff:
            out.append(res)
    return out


def probe_residues(model):
    """Residuos que no son aminoacidos (las sondas) en cualquier cadena del modelo Boltz."""
    return [(ch.id, res) for ch in model for res in ch
            if not one_letter(res.resname) and res.resname.strip() not in ("HOH", "WAT")]


def protein_chains(model):
    """Cadenas con aminoacidos, en orden de archivo (Boltz: una por entrada protein del yaml)."""
    return [ch for ch in model if any(one_letter(r.resname) for r in ch)]


def protein_chain(model):
    """Cadena con mas aminoacidos (en Boltz es la A)."""
    return max(model, key=lambda ch: sum(1 for r in ch if one_letter(r.resname)))


def min_dist(a, b):
    return float(np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)))


def token_indices(model):
    """Indices de token de Boltz por residuo: 1 token por aminoacido, 1 por atomo pesado en
    residuos no polimericos, en el orden de cadenas del archivo. Devuelve (dict, n_tokens)."""
    idx, n = {}, 0
    for ch in model:
        for res in ch:
            k = 1 if one_letter(res.resname) else sum(1 for a in res if a.element != "H")
            idx[(ch.id, res.id)] = list(range(n, n + k))
            n += k
    return idx, n


def probe_confidence(model, res, pae, iface_cutoff=6.0):
    """pLDDT medio de la sonda (columna B, 0-100) y PAE medio de interfaz: entre los tokens de
    la sonda y los aminoacidos de la prediccion con algun atomo a <= iface_cutoff de ella
    (promedio de ambos sentidos, en A). PAE es NaN si el conteo de tokens no coincide."""
    plddt = float(np.mean([a.bfactor for a in res if a.element != "H"]))
    if pae is None:
        return plddt, np.nan
    idx, n = token_indices(model)
    if n != pae.shape[0]:
        return plddt, np.nan
    pxyz = heavy_xyz(res)
    near = [t for ch in model for r in ch if one_letter(r.resname)
            and min_dist(heavy_xyz(r), pxyz) <= iface_cutoff
            for t in idx[(ch.id, r.id)]]
    if not near:
        return plddt, np.nan
    p = idx[(res.get_parent().id, res.id)]
    return plddt, float((pae[np.ix_(near, p)].mean() + pae[np.ix_(p, near)].mean()) / 2)


def _pdb_atom_name(name):
    return name if len(name) >= 4 else f" {name:<3s}"


def write_pdb(path, records):
    """Escribe un PDB minimo. records: (record, atom, resname, chain, resseq, icode, xyz, bfactor, element)."""
    lines = []
    for i, (rec, name, resname, chain, resseq, icode, xyz, b, el) in enumerate(records, 1):
        x, y, z = xyz
        lines.append(f"{rec:<6s}{i % 100000:5d} {_pdb_atom_name(name)} {resname:>3s} {chain}{resseq:4d}{icode or ' '}"
                     f"   {x:8.3f}{y:8.3f}{z:8.3f}  1.00{b:6.2f}          {el.strip().upper():>2s}")
    lines.append("END")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def receptor_records(chain, out_chain="A", numbers=None):
    """Aminoacidos de la cadena (altloc ya resuelto por Biopython), sin H, como ATOM.
    numbers: {(cadena, res.id): numero} para renumerar (ver rnp_numbering)."""
    recs = []
    for res in chain:
        if not one_letter(res.resname):
            continue
        num = numbers[(res.get_parent().id, res.id)] if numbers else res.id[1]
        icode = res.id[2].strip() if num == res.id[1] else ""
        for a in res:
            if a.element != "H":
                recs.append(("ATOM", a.get_id(), res.resname.strip(), out_chain, num, icode,
                             a.coord, a.bfactor, a.element))
    return recs


def ligand_records(res_list, resname="LIG", out_chain="L"):
    """Atomos pesados del ligando como un unico residuo. Si hay nombres repetidos (ligandos de
    varias unidades) se renombran a elemento + indice para que sean unicos."""
    atoms = [a for r in res_list for a in r if a.element != "H"]
    names = [a.get_id() for a in atoms]
    if len(set(names)) != len(names):
        names = [f"{a.element.strip().upper()}{i}"[:4] for i, a in enumerate(atoms, 1)]
    return [("HETATM", n, resname, out_chain, 1, "", a.coord, a.bfactor, a.element) for n, a in zip(names, atoms)]

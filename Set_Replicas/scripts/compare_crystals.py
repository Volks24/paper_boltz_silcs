#!/usr/bin/env python3
"""RMSD de cada prediccion (model_0) contra el cristal apo y el cristal holo del caso.

Para cada caso:
  1. Baja el cristal apo (mmCIF) si falta, a apo_references_dir.
  2. Bolsillo = residuos de la cadena holo a <= site_cutoff del ligando (como el paso 3);
     se trasladan al cristal apo alineando las secuencias holo-apo.
  3. Superpone la proteina predicha sobre cada cristal (CA alineados por secuencia, con
     descarte iterativo de zonas que no superponen, igual que el paso 3) y mide:
       rmsd_core    RMSD de los CA que quedaron en el ajuste
       rmsd_global  RMSD de todos los CA alineados (con esa misma superposicion)
       rmsd_pocket  RMSD de los CA del bolsillo (con esa misma superposicion)
       rmsd_pocket_heavy  RMSD de los atomos pesados del bolsillo (cadenas laterales incluidas),
                    por nombre de atomo en residuos alineados del mismo tipo; en Phe/Tyr/Asp/
                    Glu/Arg se toma el intercambio simetrico que da menor desviacion
  4. Linea de base: lo mismo entre los dos cristales (apo sobre holo).

delta_* = rmsd_*_apo - rmsd_*_holo: > 0 la prediccion se parece mas al holo.

Salidas (results/crystal_rmsd/):
  pred_rmsd.csv     una fila por prediccion model_0 (contra apo y contra holo)
  crystal_rmsd.csv  una fila por caso: apo vs holo cristalograficos
"""
import argparse
import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from silc_boltz import structures as st  # noqa: E402
from silc_boltz.config import ROOT, load_config  # noqa: E402

# Reutiliza la descarga del paso 2.
_spec = importlib.util.spec_from_file_location("step2", HERE / "02_fetch_references.py")
step2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step2)


# Atomos equivalentes por simetria: se usa el intercambio que da menor desviacion.
SYM_SWAPS = {"PHE": [("CD1", "CD2"), ("CE1", "CE2")], "TYR": [("CD1", "CD2"), ("CE1", "CE2")],
             "ASP": [("OD1", "OD2")], "GLU": [("OE1", "OE2")], "ARG": [("NH1", "NH2")]}


def residue_dev2(ref_res, mob_res, rot, tran):
    """Desviaciones^2 de los atomos pesados con el mismo nombre (mob ya superpuesto)."""
    names = [a.get_id() for a in ref_res if a.element != "H" and a.get_id() in mob_res]
    if not names:
        return np.empty(0)
    R = np.array([ref_res[n].coord for n in names], dtype=float)
    best = None
    swaps = SYM_SWAPS.get(ref_res.resname.strip(), [])
    for flip in (False, True) if swaps else (False,):
        alias = {a: b for p in swaps for a, b in (p, p[::-1])} if flip else {}
        mob = [alias.get(n, n) for n in names]
        if any(m not in mob_res for m in mob):
            continue
        M = np.array([mob_res[m].coord for m in mob], dtype=float) @ rot + tran
        d2 = ((M - R) ** 2).sum(1)
        if best is None or d2.sum() < best.sum():
            best = d2
    return best if best is not None else np.empty(0)


def aligned_pairs(ref_seq, mob_seq):
    """Pares de indices (ref, mob) alineados por secuencia, igual que st.superpose."""
    aln = st.ALIGNER.align(ref_seq, mob_seq)[0]
    return [(a0 + k, b0 + k) for (a0, a1), (b0, _) in zip(aln.aligned[0], aln.aligned[1]) for k in range(a1 - a0)]


def compare(ref, mob_seq, mob_cas, min_aligned):
    """Superpone mob sobre ref y devuelve RMSD de nucleo, global y del bolsillo de ref."""
    sp = st.superpose(ref["seq"], ref["cas"], mob_seq, mob_cas, min_aligned)
    if sp is None:
        return dict(status="superpose_failed")
    pairs = aligned_pairs(ref["seq"], mob_seq)
    R = np.array([ref["cas"][i].coord for i, _ in pairs], dtype=float)
    M = np.array([mob_cas[j].coord for _, j in pairs], dtype=float) @ sp["rot"] + sp["tran"]
    dev2 = ((M - R) ** 2).sum(1)
    pocket = np.array([ref["site"][i] for i, _ in pairs])
    heavy = [residue_dev2(ref["cas"][i].get_parent(), mob_cas[j].get_parent(), sp["rot"], sp["tran"])
             for i, j in pairs if ref["site"][i]
             and ref["cas"][i].get_parent().resname == mob_cas[j].get_parent().resname]
    heavy = np.concatenate(heavy) if heavy else np.empty(0)
    return dict(status="ok", rmsd_core=sp["rmsd"], rmsd_global=float(np.sqrt(dev2.mean())),
                rmsd_pocket=float(np.sqrt(dev2[pocket].mean())) if pocket.any() else np.nan,
                rmsd_pocket_heavy=float(np.sqrt(heavy.mean())) if len(heavy) else np.nan,
                n_pocket_atoms=len(heavy),
                n_aligned=len(pairs), n_core=sp["n_core"], n_pocket=int(pocket.sum()),
                n_pocket_ref=int(sum(ref["site"])), seq_identity=sp["identity"])


def load_crystals(first, cfg):
    """Cadena holo con su bolsillo y cadena apo con el bolsillo trasladado."""
    holo_cif = cfg["references_dir"] / f"{first['holo']}.cif"
    apo_cif = cfg["apo_references_dir"] / f"{first['apo']}.cif"
    for cif in (holo_cif, apo_cif):
        if not cif.exists():
            return None, f"cif_missing:{cif.stem}"
    hmodel, amodel = st.load_structure(holo_cif), st.load_structure(apo_cif)
    if first["holo_chain"] not in hmodel:
        return None, "holo_chain_missing"
    if first["apo_chain"] not in amodel:
        return None, "apo_chain_missing"
    lig, _, note = st.find_ligand(hmodel, first["lig_resname"], first["lig_resseq"], first["holo_chain"],
                                  cif_path=holo_cif)
    if lig is None:
        return None, "ligand_not_found"
    hchain = hmodel[first["holo_chain"]]
    site = {id(r) for r in st.site_residues(hchain, st.ligand_xyz(lig), cfg["site_cutoff"])}
    hseq, hcas = st.seq_ca(hchain)
    aseq, acas = st.seq_ca(amodel[first["apo_chain"]])
    holo = dict(seq=hseq, cas=hcas, site=[id(ca.get_parent()) in site for ca in hcas])
    asite = [False] * len(acas)
    for i, j in aligned_pairs(hseq, aseq):
        asite[j] = holo["site"][i]
    apo = dict(seq=aseq, cas=acas, site=asite)
    return (holo, apo, note), ""


def process_case(args):
    case_rows, cfg = args
    first = case_rows[0]
    base = dict(case_id=first["case_id"], apo=first["apo"], holo=first["holo"])
    try:
        crystals, err = load_crystals(first, cfg)
    except Exception as e:  # cristal ilegible: se registra y sigue
        crystals, err = None, f"error:{type(e).__name__}"
    if crystals is None:
        return [dict(base, status=err)], []
    holo, apo, lig_match = crystals
    xtal = dict(base, lig_match=lig_match, **compare(holo, apo["seq"], apo["cas"], cfg["min_aligned_ca"]))

    rows = []
    for r in case_rows:
        row = {k: r[k] for k in ("run", "model", "case_id", "seq_state", "probe", "conc")}
        model = st.load_structure(ROOT / r["pdb_path"])
        mseq, mcas = st.seq_ca(st.protein_chain(model))
        for name, ref in (("apo", apo), ("holo", holo)):
            row.update({f"{k}_{name}": v for k, v in compare(ref, mseq, mcas, cfg["min_aligned_ca"]).items()})
        rows.append(row)
    return [xtal], rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit-cases", type=int, default=None, help="procesar solo N casos (prueba)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = cfg["results_dir"] / "crystal_rmsd"
    out.mkdir(parents=True, exist_ok=True)

    index = pd.read_csv(cfg["results_dir"] / "index.csv")
    index = index[index.model == 0]
    groups = [g.to_dict("records") for _, g in index.groupby("case_id", sort=True)]
    if args.limit_cases:
        groups = groups[:args.limit_cases]

    dest = cfg["apo_references_dir"]
    dest.mkdir(parents=True, exist_ok=True)
    ids = sorted({g[0]["apo"] for g in groups})
    with ThreadPoolExecutor(8) as ex:
        fetched = pd.DataFrame(ex.map(lambda i: step2.fetch(i, cfg["rcsb_url"], dest), ids))
    print("cristales apo:", fetched.status.value_counts().to_dict())

    xtals, preds = [], []
    with ProcessPoolExecutor(cfg["n_workers"]) as ex:
        for x, p in tqdm(ex.map(process_case, [(g, cfg) for g in groups]), total=len(groups), unit="caso"):
            xtals += x
            preds += p

    xtals, preds = pd.DataFrame(xtals), pd.DataFrame(preds)
    if len(preds):
        preds["delta_pocket"] = preds.rmsd_pocket_apo - preds.rmsd_pocket_holo
        preds["delta_pocket_heavy"] = preds.rmsd_pocket_heavy_apo - preds.rmsd_pocket_heavy_holo
        preds["delta_global"] = preds.rmsd_global_apo - preds.rmsd_global_holo
    xtals.round(3).to_csv(out / "crystal_rmsd.csv", index=False)
    preds.round(3).to_csv(out / "pred_rmsd.csv", index=False)
    print(f"casos: {len(xtals)}  " + str(xtals.status.value_counts().to_dict()))
    print(f"predicciones model_0: {len(preds)}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()

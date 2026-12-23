#!/usr/bin/env python3
"""Cuanto se parece el modelo al cristal holo y cuanto al apo, cuando la sonda encuentra el sitio.

Rehace el analisis de las Tablas S7 y S8 del SI enviado (y del parrafo conformacional de la Discussion).
OJO: los archivos de salida conservan los nombres tableS8_/tableS9_ de una numeracion
anterior del SI; ver TABLES.md.
El script original NO esta en el proyecto: existia solo compare_crystals.py, que da RMSD pero
no chi1 ni phi/psi y superpone contra cada cristal por separado. Aca se implementa lo que
describe Methods, que es otra cosa:

  - un UNICO marco de referencia: el modelo y el cristal apo se superponen sobre el holo
    (Kabsch robusto sobre los CA de toda la proteina, el mismo st.superpose del pipeline);
  - solo residuos presentes en los tres (modelo, apo, holo) y con el mismo tipo de residuo;
  - bolsillo = residuos del holo con algun atomo pesado a <= site_cutoff del ligando.
    OJO: Methods dice "centro de masa del ligando", pero todo el pipeline (st.site_residues)
    usa la distancia minima a cualquier atomo pesado del ligando, y es lo que se usa aca
    para que el bolsillo sea el mismo que en el resto del paper. Methods hay que corregirlo.

Cuatro medidas, contra el holo (d_holo) y contra el apo (d_apo):

  bb        RMSD de los atomos de backbone del bolsillo (N, CA, C, O)
  sc        RMSD de los atomos pesados de cadena lateral, con intercambio simetrico
  chi1      diferencia absoluta media de chi1 (circular, Pro excluida)
  phipsi    desviacion absoluta media de phi y psi (circular)

chi1 y phi/psi son coordenadas internas: no dependen de la superposicion.

Cercania relativa al holo, como en Methods:  (d_apo - d_holo) / max(d_apo, d_holo) * 100
Positivo = el modelo se parece mas al holo. El score combinado es el promedio con peso igual
de RMSD (bb y sc promediados), chi1 y phi/psi.

Se promedia sobre los modelos de cada sistema y sonda, y se reporta la mediana y el rango
intercuartil entre sistemas, con Wilcoxon de una muestra contra 0.

  python scripts/11_conformational.py                    # etanol y fenol, como el paper
  python scripts/11_conformational.py --old              # control: clasificacion vieja
  python scripts/11_conformational.py --probes all       # todas las sondas
  python scripts/11_conformational.py --limit-cases 20   # prueba rapida

Salidas (Set_Paper/results_paper/):
  conformational_per_model.csv   una fila por modelo (crudo, para reagrupar sin recalcular)
  conformational_crystals.csv    linea de base apo vs holo por sistema
  tableS8_conformational_shift.csv / .png
  tableS9_absolute_deviation.csv / .png
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

PAPER = Path(__file__).resolve().parents[1]
REPL = PAPER.parent / "Set_Replicas"
sys.path.insert(0, str(REPL / "src"))
from silc_boltz import structures as st  # noqa: E402
from silc_boltz.config import ROOT, load_config  # noqa: E402

NEW_CLS = PAPER / "clasification" / "resumen_sistemas_clasificacion_Dic.csv"
OLD_CLS = REPL / "clasification" / "resumen_sistemas_clasificacion(2).csv"
POCKETS = ["rigid", "flexible", "cryptic"]
LABELS = {"rigid": "Rigid", "flexible": "Flexible", "cryptic": "Cryptic", "all": "All pockets"}
SETS = ["apo", "holo"]
CUT = 2.5
OUT = PAPER / "results_paper"

BACKBONE = ("N", "CA", "C", "O")
# Atomos equivalentes por simetria (igual que compare_crystals.py).
SYM_SWAPS = {"PHE": [("CD1", "CD2"), ("CE1", "CE2")], "TYR": [("CD1", "CD2"), ("CE1", "CE2")],
             "ASP": [("OD1", "OD2")], "GLU": [("OE1", "OE2")], "ARG": [("NH1", "NH2")]}
# chi1: cuarto atomo por tipo de residuo (los tres primeros son N, CA, CB). Pro excluida.
CHI1_LAST = {"ARG": "CG", "ASN": "CG", "ASP": "CG", "CYS": "SG", "GLN": "CG", "GLU": "CG",
             "HIS": "CG", "ILE": "CG1", "LEU": "CG", "LYS": "CG", "MET": "CG", "PHE": "CG",
             "SER": "OG", "THR": "OG1", "TRP": "CG", "TYR": "CG", "VAL": "CG1"}


# ------------------------------------------------------------------ geometria
def dihedral(p0, p1, p2, p3):
    """Diedro en grados, convencion IUPAC."""
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    n = np.linalg.norm(b1)
    if n < 1e-6:
        return np.nan
    b1 = b1 / n
    v = b0 - (b0 @ b1) * b1
    w = b2 - (b2 @ b1) * b1
    if np.linalg.norm(v) < 1e-6 or np.linalg.norm(w) < 1e-6:
        return np.nan
    return np.degrees(np.arctan2((np.cross(b1, v) @ w), v @ w))


def circ_abs(a, b):
    """Diferencia absoluta de angulos en grados, por el camino corto."""
    d = np.abs(np.asarray(a, float) - np.asarray(b, float)) % 360.0
    return np.minimum(d, 360.0 - d)


def chi1(res):
    last = CHI1_LAST.get(res.resname.strip())
    if last is None:
        return np.nan
    try:
        return dihedral(*(res[n].coord.astype(float) for n in ("N", "CA", "CB", last)))
    except KeyError:
        return np.nan


def phi_psi(prev_res, res, next_res):
    """phi y psi; nan si falta el vecino o la cadena esta cortada."""
    phi = psi = np.nan
    try:
        if prev_res is not None and np.linalg.norm(prev_res["C"].coord - res["N"].coord) < 2.0:
            phi = dihedral(*(x.coord.astype(float) for x in
                             (prev_res["C"], res["N"], res["CA"], res["C"])))
        if next_res is not None and np.linalg.norm(res["C"].coord - next_res["N"].coord) < 2.0:
            psi = dihedral(*(x.coord.astype(float) for x in
                             (res["N"], res["CA"], res["C"], next_res["N"])))
    except KeyError:
        pass
    return phi, psi


# ------------------------------------------------------------------ RMSD por residuo
def _atom_dev2(ref_res, mob_res, names, rot, tran):
    """Desviaciones^2 de los atomos `names`, probando el intercambio simetrico."""
    names = [n for n in names if n in ref_res and n in mob_res]
    if not names:
        return np.empty(0)
    R = np.array([ref_res[n].coord for n in names], dtype=float)
    swaps = SYM_SWAPS.get(ref_res.resname.strip(), [])
    best = None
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


def side_names(res):
    return [a.get_id() for a in res if a.element != "H" and a.get_id() not in BACKBONE]


# ------------------------------------------------------------------ correspondencia
def pairs(ref_seq, mob_seq):
    aln = st.ALIGNER.align(ref_seq, mob_seq)[0]
    return [(a0 + k, b0 + k) for (a0, a1), (b0, _) in zip(aln.aligned[0], aln.aligned[1])
            for k in range(a1 - a0)]


def chain_residues(chain):
    """Residuos con CA, en orden, y sus vecinos para phi/psi."""
    res = [r for r in chain if st.one_letter(r.resname) and "CA" in r]
    seq = "".join(st.one_letter(r.resname) for r in res)
    return seq, res


def load_crystals(first, cfg):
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
    lig, _, note = st.find_ligand(hmodel, first["lig_resname"], first["lig_resseq"],
                                  first["holo_chain"], cif_path=holo_cif)
    if lig is None:
        return None, "ligand_not_found"
    hchain, achain = hmodel[first["holo_chain"]], amodel[first["apo_chain"]]
    hseq, hres = chain_residues(hchain)
    aseq, ares = chain_residues(achain)
    site = {id(r) for r in st.site_residues(hchain, st.ligand_xyz(lig), cfg["site_cutoff"])}
    return dict(hseq=hseq, hres=hres, aseq=aseq, ares=ares,
                in_site=[id(r) in site for r in hres], lig_match=note), ""


def measures(hres, ores, idx, rot, tran, hres_all, ores_all, h_i, o_i):
    """Las cuatro medidas entre el holo (referencia) y otra estructura ya superpuesta.

    idx: lista de (i_holo, i_other) de residuos del bolsillo presentes en ambos y del mismo tipo.
    h_i / o_i: posicion de cada residuo en su cadena completa, para los vecinos de phi/psi.
    """
    bb, sc, dchi, dang = [], [], [], []
    for i, j in idx:
        r, m = hres[i], ores[j]
        bb.append(_atom_dev2(r, m, BACKBONE, rot, tran))
        sc.append(_atom_dev2(r, m, side_names(r), rot, tran))
        if r.resname.strip() != "PRO":
            c1r, c1m = chi1(r), chi1(m)
            if not (np.isnan(c1r) or np.isnan(c1m)):
                dchi.append(circ_abs(c1r, c1m))
        ri, mi = h_i[i], o_i[j]
        pr = phi_psi(hres_all[ri - 1] if ri > 0 else None, r,
                     hres_all[ri + 1] if ri + 1 < len(hres_all) else None)
        pm = phi_psi(ores_all[mi - 1] if mi > 0 else None, m,
                     ores_all[mi + 1] if mi + 1 < len(ores_all) else None)
        for a, b in zip(pr, pm):
            if not (np.isnan(a) or np.isnan(b)):
                dang.append(circ_abs(a, b))
    bb = np.concatenate(bb) if bb else np.empty(0)
    sc = np.concatenate(sc) if sc else np.empty(0)
    return dict(bb=float(np.sqrt(bb.mean())) if len(bb) else np.nan,
                sc=float(np.sqrt(sc.mean())) if len(sc) else np.nan,
                chi1=float(np.mean(dchi)) if dchi else np.nan,
                phipsi=float(np.mean(dang)) if dang else np.nan,
                n_res=len(idx), n_bb=len(bb), n_sc=len(sc), n_chi1=len(dchi), n_ang=len(dang))


def process_case(args):
    case_rows, cfg = args
    first = case_rows[0]
    base = dict(case_id=first["case_id"], apo=first["apo"], holo=first["holo"])
    try:
        xt, err = load_crystals(first, cfg)
    except Exception as e:
        xt, err = None, f"error:{type(e).__name__}"
    if xt is None:
        return [dict(base, status=err)], []

    hseq, hres, aseq, ares = xt["hseq"], xt["hres"], xt["aseq"], xt["ares"]
    hcas, acas = [r["CA"] for r in hres], [r["CA"] for r in ares]
    sp_a = st.superpose(hseq, hcas, aseq, acas, cfg["min_aligned_ca"])
    if sp_a is None:
        return [dict(base, status="superpose_failed_apo")], []
    ha = {i: j for i, j in pairs(hseq, aseq)}

    # linea de base del cristal: apo vs holo, sobre los residuos del bolsillo
    idx_a = [(i, ha[i]) for i in range(len(hres))
             if xt["in_site"][i] and i in ha and hres[i].resname == ares[ha[i]].resname]
    xrow = dict(base, status="ok", lig_match=xt["lig_match"], n_site=sum(xt["in_site"]),
                **measures(hres, ares, idx_a, sp_a["rot"], sp_a["tran"],
                           hres, ares, list(range(len(hres))), list(range(len(ares)))))

    rows = []
    for r in case_rows:
        row = {k: r[k] for k in ("run", "model", "case_id", "seq_state", "probe", "conc")}
        try:
            mstr = st.load_structure(ROOT / r["pdb_path"])
            mseq, mres = chain_residues(st.protein_chain(mstr))
        except Exception as e:
            rows.append(dict(row, status=f"error:{type(e).__name__}"))
            continue
        mcas = [x["CA"] for x in mres]
        sp_m = st.superpose(hseq, hcas, mseq, mcas, cfg["min_aligned_ca"])
        if sp_m is None:
            rows.append(dict(row, status="superpose_failed_model"))
            continue
        hm = {i: j for i, j in pairs(hseq, mseq)}
        # solo residuos del bolsillo presentes en los TRES y del mismo tipo
        tri = [i for i in range(len(hres)) if xt["in_site"][i] and i in ha and i in hm
               and hres[i].resname == ares[ha[i]].resname == mres[hm[i]].resname]
        if not tri:
            rows.append(dict(row, status="no_common_residues"))
            continue
        hi = list(range(len(hres)))
        vs_h = measures(hres, mres, [(i, hm[i]) for i in tri], sp_m["rot"], sp_m["tran"],
                        hres, mres, hi, list(range(len(mres))))
        # contra el apo: el apo se lleva al marco del holo y se compara con el modelo ya ahi
        vs_a = measures_vs_apo(hres, ares, mres, tri, ha, hm, sp_a, sp_m)
        rows.append(dict(row, status="ok", n_site=sum(xt["in_site"]),
                         **{f"{k}_holo": v for k, v in vs_h.items()},
                         **{f"{k}_apo": v for k, v in vs_a.items()}))
    return [xrow], rows


def measures_vs_apo(hres, ares, mres, tri, ha, hm, sp_a, sp_m):
    """Modelo contra apo, los dos en el marco del holo.

    Para las distancias se comparan las coordenadas del modelo (rot/tran de sp_m) con las del
    apo (rot/tran de sp_a); chi1 y phi/psi son internas y no dependen del marco.
    """
    bb, sc, dchi, dang = [], [], [], []
    for i in tri:
        a, m = ares[ha[i]], mres[hm[i]]
        for names, acc in ((BACKBONE, bb), (tuple(side_names(a)), sc)):
            nm = [n for n in names if n in a and n in m]
            if not nm:
                continue
            A = np.array([a[n].coord for n in nm], dtype=float) @ sp_a["rot"] + sp_a["tran"]
            swaps = SYM_SWAPS.get(a.resname.strip(), [])
            best = None
            for flip in (False, True) if swaps else (False,):
                alias = {x: y for p in swaps for x, y in (p, p[::-1])} if flip else {}
                mob = [alias.get(n, n) for n in nm]
                if any(x not in m for x in mob):
                    continue
                M = np.array([m[x].coord for x in mob], dtype=float) @ sp_m["rot"] + sp_m["tran"]
                d2 = ((M - A) ** 2).sum(1)
                if best is None or d2.sum() < best.sum():
                    best = d2
            if best is not None:
                acc.append(best)
        if a.resname.strip() != "PRO":
            c1a, c1m = chi1(a), chi1(m)
            if not (np.isnan(c1a) or np.isnan(c1m)):
                dchi.append(circ_abs(c1a, c1m))
        ia, im = ha[i], hm[i]
        pa = phi_psi(ares[ia - 1] if ia > 0 else None, a,
                     ares[ia + 1] if ia + 1 < len(ares) else None)
        pm = phi_psi(mres[im - 1] if im > 0 else None, m,
                     mres[im + 1] if im + 1 < len(mres) else None)
        for x, y in zip(pa, pm):
            if not (np.isnan(x) or np.isnan(y)):
                dang.append(circ_abs(x, y))
    bb = np.concatenate(bb) if bb else np.empty(0)
    sc = np.concatenate(sc) if sc else np.empty(0)
    return dict(bb=float(np.sqrt(bb.mean())) if len(bb) else np.nan,
                sc=float(np.sqrt(sc.mean())) if len(sc) else np.nan,
                chi1=float(np.mean(dchi)) if dchi else np.nan,
                phipsi=float(np.mean(dang)) if dang else np.nan,
                n_res=len(tri), n_bb=len(bb), n_sc=len(sc), n_chi1=len(dchi), n_ang=len(dang))


# ------------------------------------------------------------------ seleccion de modelos
def select(probes, limit):
    """Modelos con la sonda sobre el ligando, 1 copia, muestra 0, QC ok, de apo y holo."""
    out = []
    for s in SETS:
        cfgp = REPL / "config" / f"{s}.yaml"
        qc = yaml.safe_load(open(cfgp))["qc"]
        idx = pd.read_csv(REPL / f"results_{s}" / "index.csv", low_memory=False)
        r = pd.read_csv(REPL / f"results_{s}" / "probe_runs.csv", low_memory=False)
        ref = pd.read_csv(REPL / f"results_{s}" / "reference_sites.csv")
        good = set(ref.loc[ref.lig_match.isin(qc["lig_match_ok"]), "case_id"])
        r = r[r.status.eq("ok") & r.case_id.isin(good) & (r.align_rmsd <= qc["max_align_rmsd"])
              & (r.seq_identity >= qc["min_seq_identity"]) & (r.model == 0)
              & (r.conc == 1) & (r.best_min_dist <= CUT)]
        if probes:
            r = r[r.probe.isin(probes)]
        keep = idx[(idx.model == 0) & idx.run.isin(set(r.run))].copy()
        keep["set"] = s
        out.append(keep)
    sel = pd.concat(out, ignore_index=True)
    cases = sorted(sel.case_id.unique())
    if limit:
        cases = cases[:limit]
        sel = sel[sel.case_id.isin(cases)]
    return sel


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", action="store_true", help="agrupar con la clasificacion vieja")
    ap.add_argument("--probes", default="ethanol,phenol",
                    help="sondas separadas por coma, o 'all' (default: ethanol,phenol)")
    ap.add_argument("--limit-cases", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reuse", action="store_true",
                    help="no recalcular: leer conformational_per_model.csv y solo reagrupar")
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    per_model = OUT / "conformational_per_model.csv"
    probes = None if args.probes == "all" else [p.strip() for p in args.probes.split(",")]

    if args.reuse and per_model.exists():
        preds = pd.read_csv(per_model)
        xtals = pd.read_csv(OUT / "conformational_crystals.csv")
    else:
        cfg = load_config(REPL / "config" / "apo.yaml")   # rutas de cristales, iguales en ambos
        sel = select(probes, args.limit_cases)
        print(f"modelos seleccionados: {len(sel)}  sistemas: {sel.case_id.nunique()}")
        groups = [g.to_dict("records") for _, g in sel.groupby("case_id", sort=True)]
        xt, pr = [], []
        with ProcessPoolExecutor(args.workers) as ex:
            for a, b in tqdm(ex.map(process_case, [(g, cfg) for g in groups]),
                             total=len(groups), unit="caso"):
                xt += a
                pr += b
        xtals, preds = pd.DataFrame(xt), pd.DataFrame(pr)
        xtals.to_csv(OUT / "conformational_crystals.csv", index=False, float_format="%.4f")
        preds.to_csv(per_model, index=False, float_format="%.4f")
        print(f"\nsistemas: {len(xtals)}  {xtals.status.value_counts().to_dict()}")
        print(f"modelos: {len(preds)}  {preds.status.value_counts().to_dict()}")

    report(preds, xtals, args)


def report(preds, xtals, args):
    from scipy.stats import wilcoxon
    cls = (pd.read_csv(OLD_CLS if args.old else NEW_CLS, usecols=["system", "classification"])
           .rename(columns={"system": "case_id", "classification": "pocket"}))
    p = preds[preds.status.eq("ok")].merge(cls, on="case_id")
    p = p[p.pocket.isin(POCKETS)]

    # cercania relativa al holo
    for k in ("bb", "sc", "chi1", "phipsi"):
        a, h = p[f"{k}_apo"], p[f"{k}_holo"]
        p[f"rel_{k}"] = 100 * (a - h) / np.maximum(a, h)
    p["rel_combined"] = (p[["rel_bb", "rel_sc"]].mean(axis=1) + p.rel_chi1 + p.rel_phipsi) / 3

    # promedio por sistema y sonda, mediana e IQR entre sistemas
    keys = ["rel_combined", "rel_bb", "rel_sc", "rel_chi1", "rel_phipsi"]
    g = p.groupby(["case_id", "pocket", "probe"])[keys].mean().reset_index()

    print("\n" + "=" * 78)
    print("TABLA S8  cercania relativa al holo (%)  ·  clasificacion "
          + ("VIEJA" if args.old else "NUEVA"))
    print("=" * 78)
    rows = {}
    for pk in POCKETS + ["all"]:
        for pr in sorted(g.probe.unique()):
            x = g[(g.probe == pr) & ((g.pocket == pk) if pk != "all" else True)]
            if len(x) < 8:
                continue
            cell = {"n": len(x)}
            for k in keys:
                v = x[k].dropna()
                if len(v) < 6:
                    cell[k] = "–"
                    continue
                pv = wilcoxon(v).pvalue
                star = "***" if pv < 1e-3 else "**" if pv < 1e-2 else "*" if pv < 0.05 else ""
                q1, q3 = v.quantile([0.25, 0.75])
                cell[k] = f"{v.median():+.1f} [{q1:+.0f},{q3:+.0f}]{star}"
            rows[(LABELS[pk], pr.capitalize())] = cell
    s8 = pd.DataFrame(rows).T
    s8.columns = ["n", "Combined", "Backbone", "Side chains", "χ1", "φ/ψ"]
    print(s8.to_string())

    print("\n" + "=" * 78)
    print("TABLA S9  desviacion absoluta contra el holo (mediana)")
    print("=" * 78)
    abs_keys = ["bb_holo", "sc_holo", "chi1_holo", "phipsi_holo"]
    ga = p.groupby(["case_id", "pocket", "probe"])[abs_keys].mean().reset_index()
    rows = {}
    for pk in POCKETS:
        for pr in sorted(ga.probe.unique()):
            x = ga[(ga.pocket == pk) & (ga.probe == pr)]
            if len(x) < 8:
                continue
            rows[(LABELS[pk], pr.capitalize())] = {
                "n": len(x),
                "Backbone (Å)": f"{x.bb_holo.median():.2f}",
                "Side chains (Å)": f"{x.sc_holo.median():.2f}",
                "χ1 (°)": f"{x.chi1_holo.median():.1f}",
                "φ/ψ (°)": f"{x.phipsi_holo.median():.1f}"}
    s9 = pd.DataFrame(rows).T
    print(s9.to_string())

    # linea de base: los dos cristales entre si
    xo = xtals[xtals.status.eq("ok")].merge(cls, on="case_id")
    xo = xo[xo.pocket.isin(POCKETS)]
    print("\nLINEA DE BASE cristal apo vs holo (mediana, bolsillo):")
    for pk in POCKETS + ["all"]:
        x = xo if pk == "all" else xo[xo.pocket == pk]
        if not len(x):
            continue
        print(f"  {LABELS[pk]:12s} n={len(x):4d}  bb {x.bb.median():.2f} Å   "
              f"sc {x.sc.median():.2f} Å   χ1 {x.chi1.median():.1f}°   φ/ψ {x.phipsi.median():.1f}°")

    if args.old:
        print("\n(control con la clasificacion vieja: no se escriben tablas)")
        return
    s8.to_csv(OUT / "tableS8_conformational_shift.csv")
    s9.to_csv(OUT / "tableS9_absolute_deviation.csv")
    print(f"\n-> {OUT}/tableS8_conformational_shift.csv")
    print(f"-> {OUT}/tableS9_absolute_deviation.csv")


if __name__ == "__main__":
    main()

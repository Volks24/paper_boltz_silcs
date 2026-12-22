#!/usr/bin/env python3
"""¿La sonda toca los mismos residuos que el ligando cristalografico, mas de lo esperado al azar?

Para cada copia de sonda (muestra 0 de Boltz, predicciones que pasan el QC), en el marco del
cristal holo (results/probe_atoms.csv.gz, paso 3):
  site  residuos de la cadena holo a <= site_cutoff del ligando (bolsillo, igual que el paso 3)
  L     residuos que hacen alguna interaccion validada con el ligando (Interactions-search,
        results/interactions/crystal_interactions.csv, paso 5); se identifican por numero + nombre
  P     residuos del bolsillo con algun atomo pesado a <= --contact de la sonda

  touches_L   la sonda toca al menos un residuo de L
  precision   |P n L| / |P|        recall  |P n L| / |L|
Linea de base al azar: |P| residuos tomados al azar del bolsillo (hipergeometrica):
  exp_touch       1 - C(|site|-|L|, |P|) / C(|site|, |P|)
  exp_precision   |L| / |site|
Solo entran en los resumenes las copias que tocan el bolsillo (|P| > 0).

Con --pocket-cutoff 4.5 el bolsillo de referencia es solo la primera capa de residuos alrededor del
ligando: la pregunta pasa a ser si, entre los residuos que rodean al ligando, la sonda prefiere los
que hacen interacciones (salida en results/residues_shell4.5A/).

Salidas (results/residues/):
  copy_residues.csv      una fila por copia de sonda
  residue_summary.csv    observado vs esperado por set de filas (conc x sonda x bolsillo x sobre el ligando)
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from silc_boltz import structures as st  # noqa: E402
from silc_boltz.config import load_config  # noqa: E402


def process_case(args):
    meta, copies, L, cfg = args
    cif = cfg["references_dir"] / f"{meta['holo']}.cif"
    model = st.load_structure(cif)
    if st.is_rnp(meta):
        lig, chains, _, _ = st.rnp_reference(model, cif, meta)
        nums = st.rnp_numbering(chains)     # misma numeracion que el receptor del paso 5
    else:
        lig, _, _ = st.find_ligand(model, meta["lig_resname"], int(meta["lig_resseq"]), meta["holo_chain"], cif_path=cif)
        chains, nums = ([model[meta["holo_chain"]]] if lig is not None else []), None
    if lig is None:
        return []
    site = [r for c in chains for r in st.site_residues(c, st.ligand_xyz(lig), cfg["site_cutoff"])]
    keys = [(nums[(r.get_parent().id, r.id)] if nums else r.id[1], r.resname.strip()) for r in site]
    xyz = np.vstack([st.heavy_xyz(r) for r in site])
    owner = np.concatenate([[k] * len(st.heavy_xyz(r)) for k, r in enumerate(site)])
    Ls = {k for k in keys if k in L}
    n_site, n_L = len(set(keys)), len(Ls)
    rows = []
    for (run, chain), g in copies.groupby(["run", "probe_chain"]):
        d = cdist(g[["x", "y", "z"]].to_numpy(), xyz).min(axis=0)
        P = {keys[k] for k in np.unique(owner[d <= cfg["contact"]])}
        nP, nPL = len(P), len(P & Ls)
        exp_touch = 1 - comb(n_site - n_L, nP) / comb(n_site, nP) if nP else np.nan
        rows.append(dict(run=run, probe_chain=chain, case_id=meta["case_id"], n_site=n_site, n_L=n_L, n_P=nP,
                         n_PL=nPL, touches_L=nPL > 0 if nP else np.nan,
                         precision=nPL / nP if nP else np.nan, recall=nPL / n_L if n_L else np.nan,
                         exp_touch=exp_touch, exp_precision=n_L / n_site if n_site else np.nan))
    return rows


def summarize(df, keys):
    rows = []
    for k, g in df.groupby(keys, observed=True):
        k = k if isinstance(k, tuple) else (k,)
        obs, exp = g.touches_L.astype(float), g.exp_touch
        sd = np.sqrt((exp * (1 - exp)).sum())
        rows.append(dict(zip(keys, k), n_copies=len(g), n_cases=g.case_id.nunique(),
                         touch_obs=100 * obs.mean(), touch_exp=100 * exp.mean(),
                         touch_z=(obs.sum() - exp.sum()) / sd if sd else np.nan,
                         precision_obs=100 * g.precision.mean(), precision_exp=100 * g.exp_precision.mean(),
                         enrichment=g.precision.mean() / g.exp_precision.mean(),
                         recall=100 * g.recall.mean(), residues_touched=g.n_P.mean()))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--contact", type=float, default=4.0, help="distancia sonda-residuo para contacto (A)")
    ap.add_argument("--cutoff", type=float, default=2.5, help="sonda 'sobre el ligando' (A)")
    ap.add_argument("--pocket-cutoff", type=float, default=None,
                    help="radio del bolsillo de referencia (A); por defecto site_cutoff del config. Con ~4.5 la linea "
                         "de base es solo la primera capa de residuos alrededor del ligando")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cfg["contact"] = args.contact
    if args.pocket_cutoff:
        cfg["site_cutoff"] = args.pocket_cutoff
    res = cfg["results_dir"]
    out = res / ("residues" if not args.pocket_cutoff else f"residues_shell{args.pocket_cutoff:g}A")
    out.mkdir(parents=True, exist_ok=True)

    # QC igual que sweep_hits.py, muestra 0
    runs = pd.read_csv(res / "probe_runs.csv")
    sites = pd.read_csv(res / "reference_sites.csv")
    qc = cfg["qc"]
    good = set(sites.loc[sites.lig_match.isin(qc["lig_match_ok"]), "case_id"])
    runs = runs[runs.status.eq("ok") & runs.case_id.isin(good) & (runs.align_rmsd <= qc["max_align_rmsd"])
                & (runs.seq_identity >= qc["min_seq_identity"]) & (runs.model == 0)]
    if cfg.get("pocket_classification"):
        cls = pd.read_csv(cfg["pocket_classification"], usecols=["system", "classification"])
        runs = runs.merge(cls.rename(columns={"system": "case_id", "classification": "pocket"}), on="case_id")
        runs = runs[runs.pocket.isin(cfg["pocket_classes"])]
    else:
        runs = runs.assign(pocket="unclassified")   # sin clasificacion (el resumen ya agrega 'all')

    inter = pd.read_csv(res / "interactions" / "crystal_interactions.csv")
    inter = inter[inter.Interaction.eq("Yes")]
    L = {c: set(zip(g["Pos R"], g.Res)) for c, g in inter.groupby("case_id")}
    runs = runs[runs.case_id.isin(L)]

    atoms = pd.read_csv(res / "probe_atoms.csv.gz")
    atoms = atoms[atoms.model == 0].merge(runs[["run", "case_id"]], on="run")
    meta = runs.drop_duplicates("case_id").set_index("case_id")
    jobs = [(dict(meta.loc[c], case_id=c), g, L[c], cfg) for c, g in atoms.groupby("case_id")]
    rows = []
    with ProcessPoolExecutor(cfg["n_workers"]) as ex:
        for r in tqdm(ex.map(process_case, jobs), total=len(jobs), unit="caso"):
            rows += r

    copies = pd.read_csv(res / "probe_copies.csv", usecols=["run", "model", "probe_chain", "min_dist"])
    df = (pd.DataFrame(rows).merge(runs[["run", "probe", "conc", "pocket"]], on="run")
          .merge(copies[copies.model == 0].drop(columns="model"), on=["run", "probe_chain"]))
    df["on_ligand"] = df.min_dist <= args.cutoff
    df.to_csv(out / "copy_residues.csv", index=False, float_format="%.4f")

    d = df[df.n_P > 0].assign(probe_all="all", pocket_all="all", lig_all="all")
    parts = []
    for probe in ("probe", "probe_all"):
        for pocket in ("pocket", "pocket_all"):
            for lig in ("on_ligand", "lig_all"):
                s = summarize(d, ["conc", probe, pocket, lig])
                parts.append(s.rename(columns={probe: "probe", pocket: "pocket", lig: "on_ligand"}))
    summ = pd.concat(parts, ignore_index=True)
    summ.to_csv(out / "residue_summary.csv", index=False, float_format="%.3f")

    print(f"copias: {len(df)}  tocan el bolsillo: {len(d)} ({100 * len(d) / len(df):.1f}%)")
    show = summ[(summ.probe == "all") & (summ.pocket == "all")]
    cols = ["conc", "on_ligand", "n_copies", "touch_obs", "touch_exp", "touch_z", "precision_obs", "precision_exp",
            "enrichment", "recall", "residues_touched"]
    print(show[cols].round(2).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()

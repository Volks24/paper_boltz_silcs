#!/usr/bin/env python3
"""Rastrillaje: % de sondas sobre el ligando cristalografico, por prediccion y por copia.

Usa results/probe_runs.csv y probe_copies.csv (paso 3) con el QC de config.yaml
(ligando bien identificado, align_rmsd y seq_identity). Acierto = distancia minima
sonda-ligando (cualquier atomo pesado) <= --cutoff, ya superpuesta la prediccion sobre
el cristal holo por CA.

Niveles:
  prediction  la prediccion acierta si su mejor copia acierta (x5 = 5 intentos)
  copy        cada copia de sonda por separado (no favorece a las corridas con mas copias)
Muestras de Boltz:
  model_0     solo la de mayor confidence_score
  any_of_5    (solo prediction) el par caso-sonda acierta si alguna de las 5 muestras acierta
  all_5       las 5 muestras como predicciones/copias independientes
Subconjuntos:
  all         todas las predicciones de cada concentracion
  common      solo pares (caso, sonda) presentes en todas las concentraciones

Salidas (results/sweep/):
  sweep_<cut>A_long.csv          una fila por subset x nivel x muestras x bolsillo x sonda x conc
                                 (n, n_hit, %, IC 95% Wilson); bolsillo 'all' = todos juntos
  sweep_<cut>A_pct.csv           solo %, filas = bolsillo x sonda, columnas = subset/nivel/muestras/conc

Si config tiene pocket_classification, solo entran los casos de pocket_classes.
  sweep_<cut>A_copies_hit.csv    por prediccion (model_0): cuantas de sus copias aciertan (0..conc)
  dist_bins.csv                  distribucion de la distancia minima de cada copia (model_0) en
                                 intervalos, por bolsillo x sonda x conc (% de las copias); no depende del corte
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from silc_boltz.config import load_config  # noqa: E402


DIST_BINS = [0, 1, 2, 2.5, 3, 4, 6, 10, np.inf]
DIST_LABELS = ["<1", "1-2", "2-2.5", "2.5-3", "3-4", "4-6", "6-10", ">=10"]


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return 100 * (c - h), 100 * (c + h)


def rates(df, keys, pockets):
    rows = []
    for pocket in pockets + ["all"]:
        for probe in sorted(df.probe.unique()) + ["all"]:
            for conc in sorted(df.conc.unique()):
                g = df[(df.conc == conc) & ((df.probe == probe) | (probe == "all"))
                       & ((df.pocket == pocket) | (pocket == "all"))]
                k, n = int(g.hit.sum()), len(g)
                lo, hi = wilson(k, n)
                rows.append(dict(keys, pocket=pocket, probe=probe, conc=conc, n=n, n_cases=g.case_id.nunique(),
                                 n_hit=k, pct_hit=100 * k / n if n else np.nan, ci_low=lo, ci_high=hi))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--cutoff", type=float, default=2.5, help="distancia minima sonda-ligando (A)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    res = cfg["results_dir"]
    out = res / "sweep"
    out.mkdir(parents=True, exist_ok=True)
    cut = args.cutoff

    runs = pd.read_csv(res / "probe_runs.csv")
    copies = pd.read_csv(res / "probe_copies.csv")
    sites = pd.read_csv(res / "reference_sites.csv")
    qc = cfg["qc"]
    good = set(sites.loc[sites.lig_match.isin(qc["lig_match_ok"]), "case_id"])
    runs = runs[runs.status.eq("ok") & runs.case_id.isin(good) & (runs.align_rmsd <= qc["max_align_rmsd"])
                & (runs.seq_identity >= qc["min_seq_identity"])].copy()
    runs["hit"] = runs.best_min_dist <= cut
    pockets = []
    if cfg.get("pocket_classification"):
        cls = pd.read_csv(cfg["pocket_classification"], usecols=["system", "classification"])
        runs = runs.merge(cls.rename(columns={"system": "case_id", "classification": "pocket"}), on="case_id",
                          how="left")
        pockets = [p for p in cfg["pocket_classes"] if p in set(runs.pocket)]
        n0 = len(runs)
        runs = runs[runs.pocket.isin(pockets)].copy()
        print(f"con tipo de bolsillo {pockets}: {len(runs)}/{n0} predicciones")
    else:
        runs["pocket"] = "all"
    copies = copies.merge(runs[["run", "model", "case_id", "probe", "conc", "pocket"]], on=["run", "model"],
                          how="inner")
    copies["hit"] = copies.min_dist <= cut
    print(f"QC: {len(runs)} predicciones, {runs.case_id.nunique()} casos, {len(copies)} copias")

    concs = sorted(int(c) for c in runs.conc.unique())
    m0 = runs[runs.model == 0]
    common = set.intersection(*[set(zip(g.case_id, g.probe)) for _, g in m0.groupby("conc")])
    keep = lambda d: d[[k in common for k in zip(d.case_id, d.probe)]]
    print(f"pares caso-sonda en todas las concentraciones {concs}: {len(common)}")

    rows = []
    for subset, sel in (("all", lambda d: d), ("common", keep)):
        r, c = sel(runs), sel(copies)
        any5 = r.groupby(["case_id", "probe", "conc", "pocket"]).hit.any().reset_index()
        tables = [("prediction", "model_0", r[r.model == 0]), ("prediction", "any_of_5", any5),
                  ("prediction", "all_5", r), ("copy", "model_0", c[c.model == 0]), ("copy", "all_5", c)]
        for level, samples, d in tables:
            rows += rates(d, dict(subset=subset, level=level, samples=samples), pockets)
    long = pd.DataFrame(rows)
    long.to_csv(out / f"sweep_{cut:g}A_long.csv", index=False, float_format="%.1f")

    wide = long.pivot_table(index=["pocket", "probe"], columns=["subset", "level", "samples", "conc"],
                            values="pct_hit")
    probes = sorted(set(long.probe) - {"all"}) + ["all"]
    wide = wide.reindex(pd.MultiIndex.from_product([pockets + ["all"], probes], names=["pocket", "probe"]))
    wide.columns = ["_".join(map(str, c[:3])) + f"_x{c[3]}" for c in wide.columns]
    wide.to_csv(out / f"sweep_{cut:g}A_pct.csv", float_format="%.1f")

    # Cuantas copias de cada prediccion (model_0) caen sobre el ligando.
    per_run = (copies[copies.model == 0].groupby(["run", "case_id", "probe", "conc"]).hit.sum()
               .rename("n_copies_hit").reset_index())
    dist = per_run.groupby(["conc", "n_copies_hit"]).size().rename("n_predictions").reset_index()
    dist["pct"] = 100 * dist.n_predictions / dist.groupby("conc").n_predictions.transform("sum")
    dist.to_csv(out / f"sweep_{cut:g}A_copies_hit.csv", index=False, float_format="%.1f")

    # Distribucion de la distancia minima de cada copia (model_0), no depende del corte.
    c0 = copies[copies.model == 0].assign(bin=lambda d: pd.cut(d.min_dist, DIST_BINS, labels=DIST_LABELS,
                                                                 right=False))
    drows = []
    for pocket in pockets + ["all"]:
        for probe in sorted(c0.probe.unique()) + ["all"]:
            g = c0[((c0.pocket == pocket) | (pocket == "all")) & ((c0.probe == probe) | (probe == "all"))]
            n = g.groupby("conc").size()
            for (conc, b), k in g.groupby(["conc", "bin"], observed=False).size().items():
                drows.append(dict(pocket=pocket, probe=probe, conc=conc, dist_bin=b, n_copies=int(k),
                                  pct=100 * k / n[conc] if n.get(conc) else np.nan))
    dist_bins = pd.DataFrame(drows)
    dist_bins.to_csv(out / "dist_bins.csv", index=False, float_format="%.1f")

    show = long[(long.probe == "all")].pivot_table(index=["subset", "level", "samples"],
                                                   columns=["pocket", "conc"], values="pct_hit")
    show = show[[(p, c) for p in pockets + ["all"] for c in concs]]
    print(f"\n% acierto (<= {cut:g} A), todas las sondas:\n" + show.round(1).to_string())
    print("\ncopias sobre el ligando por prediccion (model_0, % de predicciones):\n"
          + dist.pivot(index="n_copies_hit", columns="conc", values="pct").fillna(0).round(1).to_string())
    print(f"-> {out}")


if __name__ == "__main__":
    main()

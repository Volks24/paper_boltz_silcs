#!/usr/bin/env python3
"""¿Cambia la ubicacion de la sonda entre las 5 muestras de Boltz (model_0 a model_4)?

Usa results/probe_runs.csv, probe_atoms.csv.gz (paso 3, sonda ya en el marco del cristal holo) y
el QC de config.yaml, sin filtrar por `models`. Solo corridas con las 5 muestras validas.

  1. Tasa de acierto (mejor copia <= --cutoff del ligando) por muestra y su confidence_score.
  2. Acuerdo: cuantas de las 5 muestras aciertan en cada corrida (0..5).
  3. Posicion (solo 1 copia): centroide de la sonda en cada muestra; distancia de cada muestra a
     model_0 y dispersion (distancia mediana al medoide de las 5). Misma ubicacion = < --same.
  4. Consenso (solo 1 copia): grupo mas grande de muestras con centroides a < --same entre si
     (enlace completo); se compara elegir model_0 con elegir una muestra del grupo mayoritario.

Salidas (results/models/):
  hit_by_model.csv        % acierto y confianza media por muestra x conc
  agreement.csv           distribucion de muestras que aciertan por corrida x conc
  position_x1.csv         una fila por corrida con 1 copia: distancias, grupo mayor, aciertos
  consensus_x1.csv        model_0 vs consenso, segun el tamano del grupo mayoritario
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from silc_boltz.config import load_config  # noqa: E402


def largest_group(D, same):
    """Indices del grupo mas grande con todas las distancias internas < same (busqueda exhaustiva, n=5)."""
    n = len(D)
    best = [0]
    for mask in range(1, 1 << n):
        idx = [i for i in range(n) if mask >> i & 1]
        if len(idx) > len(best) or (len(idx) == len(best) and 0 in idx and 0 not in best):
            if all(D[i, j] < same for a, i in enumerate(idx) for j in idx[a + 1:]):
                best = idx
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--cutoff", type=float, default=2.5, help="acierto sonda-ligando (A)")
    ap.add_argument("--same", type=float, default=2.0, help="centroides a menos de esto = misma ubicacion (A)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    res = cfg["results_dir"]
    out = res / "models"
    out.mkdir(exist_ok=True)

    runs = pd.read_csv(res / "probe_runs.csv")
    sites = pd.read_csv(res / "reference_sites.csv")
    qc = cfg["qc"]
    good = set(sites.loc[sites.lig_match.isin(qc["lig_match_ok"]), "case_id"])
    runs["ok"] = (runs.status.eq("ok") & runs.case_id.isin(good) & (runs.align_rmsd <= qc["max_align_rmsd"])
                  & (runs.seq_identity >= qc["min_seq_identity"]))
    full = runs.groupby("run").ok.transform("sum") == 5
    runs = runs[full & runs.ok].copy()
    runs["hit"] = runs.best_min_dist <= args.cutoff
    if cfg.get("pocket_classification"):
        cls = pd.read_csv(cfg["pocket_classification"], usecols=["system", "classification"])
        runs = runs.merge(cls.rename(columns={"system": "case_id", "classification": "pocket"}), on="case_id", how="left")
    else:
        runs["pocket"] = "unclassified"   # sin clasificacion (abajo ya se agrega 'all')
    print(f"corridas con las 5 muestras validas: {runs.run.nunique()}")

    # 1. acierto y confianza por muestra (bolsillo 'all' = todos)
    hm = pd.concat([runs, runs.assign(pocket="all")])
    hm = (hm.groupby(["pocket", "conc", "model"]).agg(n=("hit", "size"), pct_hit=("hit", "mean"),
                                                       confidence=("confidence_score", "mean"))
          .assign(pct_hit=lambda d: 100 * d.pct_hit).reset_index())
    hm.to_csv(out / "hit_by_model.csv", index=False, float_format="%.3f")
    hm = hm[hm.pocket == "all"]
    mono = (runs.sort_values("model").groupby("run").confidence_score
            .apply(lambda s: bool((np.diff(s.to_numpy()) <= 1e-9).all())).mean())
    print(f"corridas con confidence_score no creciente de model_0 a model_4: {100 * mono:.1f}%")

    # 2. acuerdo
    k = runs.groupby(["run", "conc"]).hit.sum().rename("n_models_hit").reset_index()
    ag = k.groupby(["conc", "n_models_hit"]).size().rename("n_runs").reset_index()
    ag["pct"] = 100 * ag.n_runs / ag.groupby("conc").n_runs.transform("sum")
    ag.to_csv(out / "agreement.csv", index=False, float_format="%.2f")

    # 3 y 4. posicion con 1 copia
    r1 = runs[runs.conc == 1]
    atoms = pd.read_csv(res / "probe_atoms.csv.gz")
    cen = (atoms[atoms.run.isin(r1.run)].groupby(["run", "model"])[["x", "y", "z"]].mean())
    hit = r1.set_index(["run", "model"]).hit
    rows = []
    for run, g in cen.groupby(level="run"):
        g = g.droplevel("run").sort_index()
        if len(g) != 5:
            continue
        D = squareform(pdist(g.to_numpy()))
        h = hit.loc[run].sort_index().to_numpy()
        grp = largest_group(D, args.same)
        medoid = D.sum(axis=1).argmin()
        pick = 0 if 0 in grp else grp[0]          # consenso: model_0 si esta en el grupo mayor
        rows.append(dict(run=run, d_to_m0_median=np.median(D[0, 1:]), d_to_m0_max=D[0, 1:].max(),
                         spread=np.median(D[medoid]), n_same_as_m0=int((D[0, 1:] < args.same).sum()),
                         group_size=len(grp), m0_in_group=0 in grp, n_models_hit=int(h.sum()),
                         hit_m0=bool(h[0]), hit_consensus=bool(h[pick]),
                         group_hit_frac=h[grp].mean()))
    pos = pd.DataFrame(rows).merge(r1[r1.model == 0][["run", "case_id", "probe", "pocket"]], on="run")
    pos.to_csv(out / "position_x1.csv", index=False, float_format="%.3f")

    cons = []
    for pocket, gp in list(pos.groupby("pocket")) + [("all", pos)]:
        for gs, g in list(gp.groupby("group_size")) + [("all", gp)]:
            cons.append(dict(pocket=pocket, group_size=gs, n_runs=len(g), pct_runs=100 * len(g) / len(gp),
                             pct_hit_model0=100 * g.hit_m0.mean(), pct_hit_consensus=100 * g.hit_consensus.mean(),
                             pct_m0_in_group=100 * g.m0_in_group.mean(), spread_median=g.spread.median(),
                             pct_all5_hit=100 * (g.n_models_hit == 5).mean(),
                             pct_none_hit=100 * (g.n_models_hit == 0).mean()))
    cons = pd.DataFrame(cons)
    cons.to_csv(out / "consensus_x1.csv", index=False, float_format="%.2f")

    print("\n% acierto por muestra (filas) y copias (columnas):")
    print(hm.pivot(index="model", columns="conc", values="pct_hit").round(1).to_string())
    print("\nconfidence_score medio por muestra:")
    print(hm.pivot(index="model", columns="conc", values="confidence").round(3).to_string())
    print("\nmuestras que aciertan por corrida (% de corridas):")
    print(ag.pivot(index="n_models_hit", columns="conc", values="pct").fillna(0).round(1).to_string())
    print(f"\n1 copia, {len(pos)} corridas. Distancia de cada muestra a model_0 (mediana por corrida):")
    print(pos.d_to_m0_median.describe(percentiles=[.25, .5, .75, .9]).round(2).to_string())
    print("muestras (de 4) en el mismo lugar que model_0:",
          pos.n_same_as_m0.value_counts(normalize=True).sort_index().mul(100).round(1).to_dict())
    print("\nconsenso vs model_0:")
    print(cons[cons.pocket == "all"].round(1).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()

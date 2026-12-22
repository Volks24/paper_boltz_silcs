#!/usr/bin/env python3
"""Set comun (apo + holo) con la clasificacion nueva (Dic).

Mismo criterio que Set_Replicas/scripts/common_pairs_list.py: un par caso-sonda es "comun" si
tiene una prediccion (Boltz sample 0) que pasa el QC en x1, x3 y x5. Los datos medidos y el QC
salen de Set_Replicas (config/apo.yaml y config/holo.yaml); solo cambia la clasificacion,
que se toma de Set_Paper/clasification/resumen_sistemas_clasificacion_Dic.csv.
Se excluyen discardable y unclassified (quedan rigid, flexible, cryptic).

Salidas (Set_Paper/results_common/):
  common_pairs.csv          una fila por set x caso x sonda (corrida, distancia y acierto por copias)
  common_pairs_summary.csv  pares y casos por set x clase
"""
import sys
from pathlib import Path

import pandas as pd

PAPER = Path(__file__).resolve().parents[1]
REPL = PAPER.parent / "Set_Replicas"
sys.path.insert(0, str(REPL / "src"))
from silc_boltz.config import load_config  # noqa: E402

CLASSIFICATION = PAPER / "clasification" / "resumen_sistemas_clasificacion_Dic.csv"
CLASSES = ["rigid", "flexible", "cryptic"]
CONCS = [1, 3, 5]
CUT = 2.5
OUT = PAPER / "results_common"


def common_pairs(s, cls):
    cfg = load_config(str(REPL / "config" / f"{s}.yaml"))
    res = Path(cfg["results_dir"])
    runs = pd.read_csv(res / "probe_runs.csv")
    sites = pd.read_csv(res / "reference_sites.csv")
    qc = cfg["qc"]
    good = set(sites.loc[sites.lig_match.isin(qc["lig_match_ok"]), "case_id"])
    runs = runs[runs.status.eq("ok") & runs.case_id.isin(good) & (runs.align_rmsd <= qc["max_align_rmsd"])
                & (runs.seq_identity >= qc["min_seq_identity"]) & (runs.model == 0)].copy()
    runs = runs.merge(cls, on="case_id")
    runs = runs[runs.pocket.isin(CLASSES)]
    runs["hit"] = runs.best_min_dist <= CUT

    w = runs.pivot(index=["case_id", "pocket", "probe"], columns="conc",
                   values=["run", "best_min_dist", "hit"])[[(v, c) for c in CONCS
                                                            for v in ("run", "best_min_dist", "hit")]]
    w = w.dropna()                       # comun = presente (y con QC ok) en las tres
    w.columns = [f"{v}_x{c}" for v, c in w.columns]
    return w.reset_index().assign(set=s)


def main():
    cls = (pd.read_csv(CLASSIFICATION, usecols=["system", "classification"])
           .rename(columns={"system": "case_id", "classification": "pocket"}))
    d = pd.concat([common_pairs(s, cls) for s in ("apo", "holo")])
    d["pocket"] = pd.Categorical(d.pocket, CLASSES, ordered=True)
    d = d[["set"] + [c for c in d.columns if c != "set"]].sort_values(["set", "pocket", "case_id", "probe"])

    OUT.mkdir(exist_ok=True)
    d.to_csv(OUT / "common_pairs.csv", index=False, float_format="%.3f")

    summ = d.groupby(["set", "pocket"], observed=True).agg(pairs=("probe", "size"), cases=("case_id", "nunique"))
    tot = d.groupby("set").agg(pairs=("probe", "size"), cases=("case_id", "nunique"))
    tot["pocket"] = "total"
    summ = pd.concat([summ.reset_index(), tot.reset_index()]).sort_values("set", kind="stable")
    summ.to_csv(OUT / "common_pairs_summary.csv", index=False)
    print(summ.to_string(index=False))
    both = set(d.loc[d.set == "apo", "case_id"]) & set(d.loc[d.set == "holo", "case_id"])
    print(f"casos presentes en apo y holo: {len(both)}")


if __name__ == "__main__":
    main()

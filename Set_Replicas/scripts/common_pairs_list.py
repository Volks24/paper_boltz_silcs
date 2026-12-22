#!/usr/bin/env python3
"""Lista de los pares caso-sonda comunes a 1, 3 y 5 copias (los que entran en la Tabla 1).

Mismos filtros que sweep_hits.py (QC de config, tipo de bolsillo, Boltz sample 0) y misma
definicion de "comun": el par tiene una prediccion que pasa el QC en x1, x3 y x5.
Apo y holo por separado (cada uno con su config).

Salida: results_paper/summary/common_pairs_cases.csv, una fila por set x caso x sonda,
con la corrida, la distancia de la mejor copia y el acierto (<= 2.5 A) para cada numero de copias.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from silc_boltz.config import load_config  # noqa: E402

CUT = 2.5
CONCS = [1, 3, 5]


def common_pairs(s):
    cfg = load_config(str(ROOT / "config" / f"{s}.yaml"))
    res = Path(cfg["results_dir"])
    runs = pd.read_csv(res / "probe_runs.csv")
    sites = pd.read_csv(res / "reference_sites.csv")
    qc = cfg["qc"]
    good = set(sites.loc[sites.lig_match.isin(qc["lig_match_ok"]), "case_id"])
    runs = runs[runs.status.eq("ok") & runs.case_id.isin(good) & (runs.align_rmsd <= qc["max_align_rmsd"])
                & (runs.seq_identity >= qc["min_seq_identity"]) & (runs.model == 0)].copy()
    cls = pd.read_csv(cfg["pocket_classification"], usecols=["system", "classification"])
    runs = runs.merge(cls.rename(columns={"system": "case_id", "classification": "pocket"}), on="case_id")
    runs = runs[runs.pocket.isin(cfg["pocket_classes"])]
    runs["hit"] = runs.best_min_dist <= CUT

    w = runs.pivot(index=["case_id", "pocket", "probe"], columns="conc",
                   values=["run", "best_min_dist", "hit"])[[(v, c) for c in CONCS
                                                            for v in ("run", "best_min_dist", "hit")]]
    w = w.dropna()                       # comun = presente (y con QC ok) en las tres
    w.columns = [f"{v}_x{c}" for v, c in w.columns]
    return w.reset_index().assign(set=s)


def main():
    d = pd.concat([common_pairs(s) for s in ("apo", "holo")])
    d = d[["set"] + [c for c in d.columns if c != "set"]].sort_values(["set", "case_id", "probe"])
    out = ROOT / "results_paper" / "summary" / "common_pairs_cases.csv"
    d.to_csv(out, index=False, float_format="%.3f")
    print(f"{out.relative_to(ROOT)}: {len(d)} pares caso-sonda")
    print(d.groupby("set").agg(pares=("probe", "size"), casos=("case_id", "nunique")).to_string())


if __name__ == "__main__":
    main()

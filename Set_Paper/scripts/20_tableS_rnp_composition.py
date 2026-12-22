#!/usr/bin/env python3
"""Tabla del SI (seccion S7): composicion del subconjunto de Runs N' Poses analizado.

Hace explicito el sesgo de seleccion que la Discussion reconoce: de los sistemas que Runs N'
Poses trae en cada intervalo de similitud con el entrenamiento de Boltz-2, cuantos llegaron a
predecirse, cuantos sobrevivieron al QC y que fraccion del intervalo original representan.

Por intervalo de similitud:
  Systems in RNP        sistemas del intervalo en rnp_similarity_classes.csv
  Predicted             sistemas con al menos una prediccion de Boltz
  Passing QC            sistemas que ademas pasan el QC de config/rnp.yaml
  Excluded by QC        Predicted - Passing QC, con el motivo desglosado en pantalla
  Coverage              Passing QC / Systems in RNP
  Predictions           predicciones que entran al analisis (8 sondas, 1 copia, sample 0)
  Detection             % con una copia a <= 2.5 A del ligando, con IC 95 % de Wilson

Mismo criterio que scripts/09_rnp_similarity.py: QC de config/rnp.yaml, corte 2.5 A,
Boltz sample 0, 1 copia, secuencia holo del cristal. El bin sim90_100 se informa aparte
porque la figura del SI lo excluye por tamano.

  python scripts/20_tableS_rnp_composition.py

Salida (Set_Paper/results_paper/): tableS_rnp_composition.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PAPER = Path(__file__).resolve().parents[1]
REPL = PAPER.parent / "Set_Replicas"
RES = REPL / "results_rnp"
CLS = REPL / "config" / "rnp_similarity_classes.csv"
CFG = REPL / "config" / "rnp.yaml"

GROUPS = ["sim00_40", "sim40_70", "sim70_90", "sim90_100", "train"]
GLAB = {"sim00_40": "< 40 %", "sim40_70": "40–70 %", "sim70_90": "70–90 %",
        "sim90_100": "> 90 %", "train": "In training"}
CUT = 2.5
OUT = PAPER / "results_paper"


def wilson(k, n, z=1.96):
    """IC de Wilson para una proporcion, en porcentaje."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def main():
    qc = yaml.safe_load(open(CFG))["qc"]
    cls = pd.read_csv(CLS)[["system", "classification"]].rename(columns={"system": "case_id",
                                                                        "classification": "pocket"})
    runs = pd.read_csv(RES / "probe_runs.csv", low_memory=False)
    sites = pd.read_csv(RES / "reference_sites.csv")

    runs = runs[(runs.model == 0) & (runs.conc == 1)].merge(cls, on="case_id")
    runs = runs[runs.pocket.isin(GROUPS)]

    good_lig = set(sites.loc[sites.lig_match.isin(qc["lig_match_ok"]), "case_id"])
    ok = (runs.status.eq("ok") & runs.case_id.isin(good_lig)
          & (runs.align_rmsd <= qc["max_align_rmsd"])
          & (runs.seq_identity >= qc["min_seq_identity"]))
    keep = runs[ok].copy()
    keep["hit"] = keep.best_min_dist <= CUT

    print("Motivos de exclusion (predicciones, sample 0, 1 copia):")
    for lab, m in (("status != ok", ~runs.status.eq("ok")),
                   ("ligand match", ~runs.case_id.isin(good_lig)),
                   ("align RMSD > 2 A", runs.align_rmsd > qc["max_align_rmsd"]),
                   ("seq identity < 0.9", runs.seq_identity < qc["min_seq_identity"])):
        print(f"  {lab:22s} {int(m.sum()):6d}  ({runs.loc[m, 'case_id'].nunique()} sistemas)")

    rows = []
    for g in GROUPS + ["all"]:
        in_rnp = (cls.pocket == g).sum() if g != "all" else cls.pocket.isin(GROUPS).sum()
        r = runs if g == "all" else runs[runs.pocket == g]
        k = keep if g == "all" else keep[keep.pocket == g]
        pred, passing = r.case_id.nunique(), k.case_id.nunique()
        hits, n = int(k.hit.sum()), len(k)
        lo, hi = wilson(hits, n)
        rows.append({"Similarity to training": GLAB.get(g, "All bins"),
                     "Systems in RNP": in_rnp, "Predicted": pred, "Passing QC": passing,
                     "Excluded by QC": pred - passing,
                     "Coverage (%)": round(100 * passing / in_rnp, 1) if in_rnp else np.nan,
                     "Predictions": n,
                     "Detection (%)": round(100 * hits / n, 1) if n else np.nan,
                     "95 % CI": f"{lo:.1f}–{hi:.1f}" if n else "–"})
    t = pd.DataFrame(rows)
    print()
    print(t.to_string(index=False))

    nd = (pd.read_csv(CLS).classification == "nd").sum()
    print(f"\nSistemas 'nd' (sin clase de similitud), excluidos de todo: {nd}")

    OUT.mkdir(exist_ok=True)
    t.to_csv(OUT / "tableS_rnp_composition.csv", index=False)
    print(f"\n{OUT}/tableS_rnp_composition.csv")


if __name__ == "__main__":
    main()

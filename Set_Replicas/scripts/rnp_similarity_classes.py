#!/usr/bin/env python3
"""Clasifica los casos de Runs N' Poses por similitud con el entrenamiento de Boltz-2.

Hace el papel de la clasificacion rigid/flexible/cryptic de los otros sets: escribe un CSV con
columnas system (= case_id) y classification, que el config usa como pocket_classification.

Clases (corte de entrenamiento de Boltz-2: 2023-06-01, RunsNPoses/scripts/build_inputs.py):
  train      release anterior al corte: el complejo estuvo (casi seguro) en el entrenamiento
  sim00_40   posterior al corte, sucos_shape_pocket_qcov_2023 < 40
  sim40_70   40 <= sim < 70
  sim70_90   70 <= sim < 90
  sim90_100  sim >= 90
  nd         posterior al corte sin valor de similitud (no entra en pocket_classes)

sucos_shape_pocket_qcov_2023 es la similitud de Skrinjar et al. (SuCOS de forma x cobertura del
bolsillo) contra el sistema mas parecido del PDB anterior a 2023-06-01.

Uso: python scripts/rnp_similarity_classes.py [--config config/rnp.yaml]   (despues de 01_build_index)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from silc_boltz.config import load_config  # noqa: E402

BINS = [(0, 40, "sim00_40"), (40, 70, "sim40_70"), (70, 90, "sim70_90"), (90, np.inf, "sim90_100")]


def classify(row):
    if not row.post_boltz_cutoff:
        return "train"
    s = row.sucos_shape_pocket_qcov_2023
    if pd.isna(s):
        return "nd"
    return next(lab for lo, hi, lab in BINS if lo <= s < hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config" / "rnp.yaml"))
    args = ap.parse_args()
    cfg = load_config(args.config)

    idx = pd.read_csv(Path(cfg["results_dir"]) / "index.csv", usecols=["case_id", "rnp_lig", "run_dir"])
    idx = idx.drop_duplicates("case_id")
    idx["name"] = idx.run_dir.str.replace(r"_holo_.*", "", regex=True)
    sysf = pd.read_csv(cfg["rnp"]["systems"], usecols=["name", "system_id"])
    lig = pd.read_csv(cfg["rnp"]["ligands"])
    m = (idx.merge(sysf, on="name", how="left")
            .merge(lig, left_on=["system_id", "rnp_lig"], right_on=["system_id", "ligand_instance_chain"],
                   how="left"))
    if m.ligand_ccd_code.isna().any():
        raise SystemExit(f"{m.ligand_ccd_code.isna().sum()} casos sin fila en ligands.csv")
    m["classification"] = m.apply(classify, axis=1)

    out = Path(cfg["pocket_classification"])
    cols = ["case_id", "classification", "system_id", "ligand_ccd_code", "release_date", "post_boltz_cutoff",
            "sucos_shape_pocket_qcov", "sucos_shape_pocket_qcov_2023", "cluster"]
    m[cols].rename(columns={"case_id": "system"}).to_csv(out, index=False)
    order = ["train"] + [b[2] for b in BINS] + ["nd"]
    print(m.classification.value_counts().reindex(order, fill_value=0).to_string())
    print(f"-> {out}")


if __name__ == "__main__":
    main()

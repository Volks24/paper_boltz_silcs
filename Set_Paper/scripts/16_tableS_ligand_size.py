#!/usr/bin/env python3
"""Tabla del SI (seccion S3): ocupancia del sitio segun el tamano del ligando.

Rehace t28_occupancy_by_lig_size de Set_Replicas sobre el SET COMUN ACTUAL.
La version anterior se calculo sobre el set comun viejo (1 831 predicciones, terciles
<= 16 / 17-26 / > 26); con la clasificacion nueva el set comun es de 1 460 pares y los
terciles pasan a <= 17 / 18-26 / > 26.

Los terciles se cortan igual que en el script original: cuantiles 1/3 y 2/3 del numero de
atomos pesados del ligando sobre las predicciones de 1 copia.

Columnas (por tercil y numero de copias):
  Found                 predicciones con al menos una copia sobre el ligando (%)
  Mean on ligand        copias sobre el ligando entre las predicciones que lo encontraron
  >= 3 on ligand        predicciones con tres o mas copias sobre el ligando (%)
  Copies outside site   copias de sonda que no estan a <= 4 A de ningun residuo del sitio (%)

  python scripts/16_tableS_ligand_size.py

Salida (Set_Paper/results_paper/): tableS_ligand_size.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parents[1]
REPL = PAPER.parent / "Set_Replicas"
sys.path.insert(0, str(REPL / "src"))
from silc_boltz.config import load_config  # noqa: E402

NEW_CLS = PAPER / "clasification" / "resumen_sistemas_clasificacion_Dic.csv"
POCKETS = ["rigid", "flexible", "cryptic"]
CONCS = [1, 3, 5]
SHOW = [3, 5]
CUT = 2.5
OUT = PAPER / "results_paper"


def load():
    cls = (pd.read_csv(NEW_CLS, usecols=["system", "classification"])
           .rename(columns={"system": "case_id", "classification": "pocket"}))
    parts, sizes = [], []
    for s in ("apo", "holo"):
        cfg = load_config(str(REPL / "config" / f"{s}.yaml"))
        res, qc = Path(cfg["results_dir"]), cfg["qc"]
        runs = pd.read_csv(res / "probe_runs.csv",
                           usecols=["run", "model", "case_id", "probe", "conc",
                                    "status", "align_rmsd", "seq_identity"])
        sites = pd.read_csv(res / "reference_sites.csv",
                            usecols=["case_id", "lig_match", "n_lig_atoms"])
        good = set(sites.loc[sites.lig_match.isin(qc["lig_match_ok"]), "case_id"])
        runs = runs[(runs.model == 0) & runs.status.eq("ok") & runs.case_id.isin(good)
                    & (runs.align_rmsd <= qc["max_align_rmsd"])
                    & (runs.seq_identity >= qc["min_seq_identity"]) & runs.conc.isin(CONCS)]
        cop = pd.read_csv(res / "probe_copies.csv", usecols=["run", "model", "min_dist", "in_site"])
        cop = cop[cop.model == 0]
        parts.append(cop.merge(runs[["run", "case_id", "probe", "conc"]], on="run").assign(set=s))
        sizes.append(sites[["case_id", "n_lig_atoms"]])

    d = pd.concat(parts).merge(cls, on="case_id")
    d = d[d.pocket.isin(POCKETS)]
    k = d.groupby(["set", "case_id", "probe"]).conc.apply(lambda s: set(CONCS) <= set(s))
    keep = set(k[k].index)
    d = d[[x in keep for x in zip(d.set, d.case_id, d.probe)]]
    return d.merge(pd.concat(sizes).drop_duplicates("case_id"), on="case_id").copy()


def main():
    d = load()
    d["hit"] = d.min_dist <= CUT

    one = d[d.conc == 1].drop_duplicates(["set", "case_id", "probe"]).n_lig_atoms
    q1, q2 = (int(round(x)) for x in one.quantile([1 / 3, 2 / 3]))
    bins = [(f"≤ {q1}", d.n_lig_atoms <= q1),
            (f"{q1 + 1}–{q2}", (d.n_lig_atoms > q1) & (d.n_lig_atoms <= q2)),
            (f"> {q2}", d.n_lig_atoms > q2)]
    print(f"terciles de atomos pesados: <= {q1}, {q1 + 1}-{q2}, > {q2}")

    rows = []
    for lab, m in bins:
        g = d[m]
        p = g.groupby(["set", "case_id", "probe", "conc"]).hit.sum().reset_index()
        for c in SHOW:
            pc, gc = p[p.conc == c], g[g.conc == c]
            rows.append({
                "Ligand heavy atoms": lab,
                "Copies per run": f"{c} copies",
                "Found (%)": round(100 * (pc.hit > 0).mean(), 1),
                "Mean on ligand (found)": round(pc.loc[pc.hit > 0, "hit"].mean(), 2),
                "≥ 3 on ligand (%)": round(100 * (pc.hit >= 3).mean(), 1),
                "Copies outside site (%)": round(100 * (~gc.in_site & ~gc.hit).mean(), 1),
                "Predictions (n)": len(pc),
            })
    t = pd.DataFrame(rows)
    print()
    print(t.to_string(index=False))

    OUT.mkdir(exist_ok=True)
    t.to_csv(OUT / "tableS_ligand_size.csv", index=False)
    print(f"\n{OUT}/tableS_ligand_size.csv")


if __name__ == "__main__":
    main()

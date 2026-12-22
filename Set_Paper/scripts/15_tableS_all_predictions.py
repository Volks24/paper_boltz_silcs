#!/usr/bin/env python3
"""Tabla del SI (seccion S3): deteccion por sonda y numero de copias, TODAS las predicciones.

Es el control del set comun: mismo analisis que la Figura 1 del texto principal, pero sobre
todas las predicciones que pasan el QC, incluyendo los pares caso-sonda que no se corrieron
con todos los numeros de copias (por eso los casos difieren entre columnas).

Diferencia con la version anterior de esta tabla: aquella se calculaba sobre TODAS las
predicciones con QC ok sin filtrar por clase de bolsillo (13 378 / 2 882 / 5 615), de modo
que incluia sistemas discardable y unclassified, que el resto del trabajo excluye. Aca se
aplica el mismo filtro que en todo el paper (rigid, flexible, cryptic), lo que da
10 881 / 2 278 / 4 563 predicciones y reproduce exactamente las cifras citadas en Results.

  python scripts/15_tableS_all_predictions.py

Salida (Set_Paper/results_paper/): tableS_all_predictions.csv
"""
import sys
from pathlib import Path

import pandas as pd

PAPER = Path(__file__).resolve().parents[1]
REPL = PAPER.parent / "Set_Replicas"
sys.path.insert(0, str(REPL / "src"))
from silc_boltz.config import load_config  # noqa: E402

NEW_CLS = PAPER / "clasification" / "resumen_sistemas_clasificacion_Dic.csv"
POCKETS = ["rigid", "flexible", "cryptic"]
CONCS = [1, 3, 5]
CUT = 2.5
OUT = PAPER / "results_paper"


def qc_runs(s):
    cfg = load_config(str(REPL / "config" / f"{s}.yaml"))
    res, qc = Path(cfg["results_dir"]), cfg["qc"]
    runs = pd.read_csv(res / "probe_runs.csv")
    sites = pd.read_csv(res / "reference_sites.csv")
    good = set(sites.loc[sites.lig_match.isin(qc["lig_match_ok"]), "case_id"])
    runs = runs[runs.status.eq("ok") & runs.case_id.isin(good)
                & (runs.align_rmsd <= qc["max_align_rmsd"])
                & (runs.seq_identity >= qc["min_seq_identity"])
                & (runs.model == 0) & runs.conc.isin(CONCS)]
    return runs.assign(set=s)


def main():
    cls = (pd.read_csv(NEW_CLS, usecols=["system", "classification"])
           .rename(columns={"system": "case_id", "classification": "pocket"}))
    d = pd.concat([qc_runs(s) for s in ("apo", "holo")]).merge(cls, on="case_id")

    unfiltered = d.conc.value_counts().sort_index()
    d = d[d.pocket.isin(POCKETS)].copy()
    d["hit"] = d.best_min_dist <= CUT

    pct = (100 * d.groupby(["probe", "conc"]).hit.mean()).unstack()[CONCS]
    n = d.groupby(["probe", "conc"]).size().unstack()[CONCS]
    pct = pct.reindex(pct[1].sort_values(ascending=False).index)
    n = n.reindex(pct.index)
    pct.loc["All probes"] = [100 * d.loc[d.conc == c, "hit"].mean() for c in CONCS]
    n.loc["All probes"] = [int((d.conc == c).sum()) for c in CONCS]

    print("Sin filtrar por clase (version anterior de la tabla):")
    print(unfiltered.to_string())
    print("\nCon filtro rigid/flexible/cryptic (esta version):")
    print(n.loc["All probes"].to_string())
    print("\n% de predicciones con >= 1 copia sobre el ligando:")
    print(pct.round(1).to_string())
    print("\nn por celda:")
    print(n.to_string())
    print("\nn por sonda, rango: x1 {}-{}, x3 {}-{}, x5 {}-{}".format(
        *[f(n.drop(index="All probes")[c]) for c in CONCS for f in (min, max)]))

    OUT.mkdir(exist_ok=True)
    out = pct.round(1).join(n, rsuffix="_n")
    out.columns = [f"pct_x{c}" for c in CONCS] + [f"n_x{c}" for c in CONCS]
    out.to_csv(OUT / "tableS_all_predictions.csv")
    print(f"\n{OUT}/tableS_all_predictions.csv")


if __name__ == "__main__":
    main()

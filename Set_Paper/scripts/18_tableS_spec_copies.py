#!/usr/bin/env python3
"""Tabla del SI (seccion S6): especificidad quimica por sonda y numero de copias.

Rehace t31_chemical_specificity_copies de Set_Replicas con la clasificacion NUEVA (Dic).
La version anterior se calculo con la clasificacion vieja, de modo que el conjunto de
sistemas incluidos no es el mismo que usa el resto del paper.

Mismo criterio que scripts/05_spec_table.py (del que reusa sites_common), pero abriendo
por numero de copias en vez de por tipo de bolsillo: grupos funcionales de sonda a <= 1.5 A
de una posicion de interaccion del ligando, entre las copias que caen sobre el ligando.

  python scripts/18_tableS_spec_copies.py

Salida (Set_Paper/results_paper/): tableS_spec_copies.csv
"""
import sys
from pathlib import Path

import pandas as pd

PAPER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER / "scripts"))
spec = __import__("05_spec_table")

POCKETS = spec.POCKETS
CONCS = [1, 3, 5]
MIN_N = spec.MIN_N
OUT = PAPER / "results_paper"


def main():
    cls = (pd.read_csv(spec.NEW_CLS, usecols=["system", "classification"])
           .rename(columns={"system": "case_id", "classification": "pocket"}))
    d = spec.sites_common(cls)
    d = d[d.pocket.isin(POCKETS) & d.on_ligand & d.conc.isin(CONCS)]

    order = d[d.conc == 1].groupby("probe").correct.mean().sort_values(ascending=False).index.tolist()
    rows, csv = {}, []
    for probe in order + ["all"]:
        lab = "All probes" if probe == "all" else probe.capitalize()
        rows[lab] = {}
        for c in CONCS:
            g = d[((d.probe == probe) | (probe == "all")) & (d.conc == c)]
            o, e = 100 * g.correct.mean(), 100 * g.exp.mean()
            rows[lab][f"{c} cop. obs/rand"] = f"{o:.0f} / {e:.0f}"
            rows[lab][f"{c} cop. enrich"] = f"{o / e:.2f}x" + ("*" if len(g) < MIN_N else "")
            csv.append(dict(probe=probe, conc=c, n=len(g), obs=o, exp=e, enrichment=o / e))
    t = pd.DataFrame(rows).T
    t.index.name = "Probe"
    print(t.to_string())

    print("\nGLOBAL por numero de copias:")
    for c in CONCS:
        g = d[d.conc == c]
        o, e = 100 * g.correct.mean(), 100 * g.exp.mean()
        print(f"  {c} copias: n={len(g):5d}  obs={o:.1f}  azar={e:.1f}  enr={o / e:.2f}x")

    out = pd.DataFrame(csv)
    out.to_csv(OUT / "tableS_spec_copies.csv", index=False, float_format="%.3f")
    print(f"\n{OUT}/tableS_spec_copies.csv")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Figura S5: deteccion vs numero de copias (1, 3, 5, 7, 10) por tipo de bolsillo y por secuencia.

Mismos datos y criterio que 03b_fig1_copies_x7x10.py (Figura 1): pares caso-sonda con QC ok en
las cinco copias, Boltz sample 0, acierto <= 2.5 A, clasificacion Dic. Todas las sondas juntas.
(A) por tipo de bolsillo (rigid / flexible / cryptic), apo + holo juntos.
(B) por secuencia dada a Boltz (APO / HOLO), bolsillos juntos.

Salidas (Set_Paper/results_paper/): figS5_copies_by_group.png y .csv
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("fig1x", HERE / "03b_fig1_copies_x7x10.py")
f1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f1)
plt = f1.plt
CONCS = f1.CONCS


def common_runs():
    cls = (pd.read_csv(f1.CLS, usecols=["system", "classification"])
           .rename(columns={"system": "case_id", "classification": "pocket"}))
    d = pd.concat([f1.qc_runs(s, c) for s, c in f1.CONFIGS]).merge(cls, on="case_id")
    d = d[d.pocket.isin(f1.POCKETS)].drop_duplicates(["set", "case_id", "probe", "conc"])
    have = d.groupby(["set", "case_id", "probe"]).conc.apply(set)
    keep = set(have[have.apply(lambda s: set(CONCS) <= s)].index)
    return d[[k in keep for k in zip(d.set, d.case_id, d.probe)]]


def curve(d, by):
    g = d.groupby([by, "conc"]).hit.agg(["sum", "size"])
    return (100 * g["sum"] / g["size"]).unstack("conc")[CONCS], g["size"].unstack("conc")[CONCS]


def main():
    d = common_runs()
    print(f"predicciones por punto: {len(d[d.conc == 1])}")
    panels = [("pocket", f1.POCKETS, {"rigid": "Rigid", "flexible": "Flexible", "cryptic": "Cryptic"},
               "A. By pocket type"),
              ("set", ["apo", "holo"], {"apo": "APO sequence", "holo": "HOLO sequence"},
               "B. By sequence given to Boltz-2")]
    allp = [100 * d[d.conc == c].hit.mean() for c in CONCS]

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), sharey=True)
    rows = []
    lo = min(allp)
    for ax, (by, groups, names, title) in zip(axes, panels):
        pct, n = curve(d, by)
        lo = min(lo, pct.min().min())
        for i, gname in enumerate(groups):
            ax.plot(CONCS, pct.loc[gname], marker="o", ms=4.5, lw=1.8, color=f1.SERIES[i],
                    label=f"{names[gname]} (n = {int(n.loc[gname, 1])})",
                    markeredgecolor=f1.SURFACE, markeredgewidth=0.8, zorder=3)
            rows.append(pd.Series(pct.loc[gname].values, index=CONCS, name=f"{by}:{gname}").to_frame().T
                        .assign(n=int(n.loc[gname, 1])))
        ax.plot(CONCS, allp, marker="o", ms=4.5, lw=2.0, ls="--", color=f1.INK, zorder=4,
                label=f"All (n = {len(d[d.conc == 1]):,})", markeredgecolor=f1.SURFACE, markeredgewidth=0.8)
        ax.set_title(title, loc="left", pad=8)
        ax.set_xlabel("Probe copies in the prediction")
        ax.set_xticks(CONCS)
        ax.set_xlim(CONCS[0] - 0.5, CONCS[-1] + 0.5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", visible=False)
        ax.legend(loc="lower right", fontsize=7.5, labelcolor=f1.INK2, handlelength=1.6)
    rows.append(pd.Series(allp, index=CONCS, name="all").to_frame().T.assign(n=len(d[d.conc == 1])))
    axes[0].set_ylabel("Predictions with ≥ 1 copy on the site (%)")
    axes[0].set_ylim(5 * np.floor(lo / 5) - 2, 100)
    fig.text(0.5, -0.04, "Hit: ≥ 1 probe copy with a heavy atom ≤ 2.5 Å from a crystal-ligand heavy atom. "
             "Boltz-2 sample 0; all probes pooled; case–probe pairs common to all copy numbers.",
             ha="center", va="top", fontsize=7.5, color=f1.MUTED)

    t = pd.concat(rows)
    print(t.round(1).to_string())
    t.to_csv(f1.OUT / "figS5_copies_by_group.csv", float_format="%.1f")
    fig.savefig(f1.OUT / "figS5_copies_by_group.png")
    print(f"\n{f1.OUT}/figS5_copies_by_group.png")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Figura del SI (seccion S5); NO quedo en el SI enviado: cercania relativa al holo, como forest plot.

Hace visible de un vistazo lo que la Table S8 del SI enviado dice en numeros: el modelo se corre hacia la
conformacion holo sobre todo en los bolsillos crypticos, y casi nada en los rigidos y
flexibles. Un panel por tipo de bolsillo; en cada uno las cuatro medidas estructurales mas
el score combinado, con etanol y fenol lado a lado.

Punto = mediana entre sistemas; barra = rango intercuartil. Positivo = mas parecido al holo.
Estrellas: Wilcoxon de una muestra contra 0 (* p<0.05, ** p<0.01, *** p<0.001).

Reusa results_paper/conformational_per_model.csv, que ya trae solo los modelos con la sonda
sobre el ligando (<= 2.5 A), 1 copia, Boltz sample 0, QC ok, etanol y fenol, apo + holo.
Mismo agrupamiento que scripts/11_conformational.py:report().

  python scripts/19_figS_conformational_forest.py

Salidas (Set_Paper/results_paper/):
  figS_conformational_forest.png / .csv
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
OUT = PAPER / "results_paper"
NEW_CLS = PAPER / "clasification" / "resumen_sistemas_clasificacion_Dic.csv"

POCKETS = ["rigid", "flexible", "cryptic"]
PLABEL = {"rigid": "Rigid", "flexible": "Flexible", "cryptic": "Cryptic"}
MEAS = [("rel_combined", "Combined"), ("rel_bb", "Backbone"), ("rel_sc", "Side chains"),
        ("rel_chi1", "χ1"), ("rel_phipsi", "φ/ψ")]
PROBES = [("ethanol", "Ethanol", "#2a78d6"), ("phenol", "Phenol", "#eb6834")]

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID_C, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 9, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID_C, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def stars(p):
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 5e-2 else ""


def main():
    cls = (pd.read_csv(NEW_CLS, usecols=["system", "classification"])
           .rename(columns={"system": "case_id", "classification": "pocket"}))
    p = pd.read_csv(OUT / "conformational_per_model.csv")
    p = p[p.status.eq("ok")].merge(cls, on="case_id")
    p = p[p.pocket.isin(POCKETS)].copy()
    for k in ("bb", "sc", "chi1", "phipsi"):
        a, h = p[f"{k}_apo"], p[f"{k}_holo"]
        p[f"rel_{k}"] = 100 * (a - h) / np.maximum(a, h)
    p["rel_combined"] = (p[["rel_bb", "rel_sc"]].mean(axis=1) + p.rel_chi1 + p.rel_phipsi) / 3

    keys = [k for k, _ in MEAS]
    g = p.groupby(["case_id", "pocket", "probe"])[keys].mean().reset_index()

    rows = []
    for pk in POCKETS:
        for probe, plab, _ in PROBES:
            sub = g[(g.pocket == pk) & (g.probe == probe)]
            for k, mlab in MEAS:
                v = sub[k].dropna()
                q1, med, q3 = np.percentile(v, [25, 50, 75])
                pv = wilcoxon(v).pvalue if len(v) > 5 else np.nan
                rows.append(dict(pocket=PLABEL[pk], probe=plab, measure=mlab, n=len(v),
                                 median=med, q1=q1, q3=q3, p=pv, sig=stars(pv)))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "figS_conformational_forest.csv", index=False, float_format="%.3f")
    print(t.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.3), sharex=True, sharey=True)
    ypos = np.arange(len(MEAS))[::-1]
    dy = 0.19

    for ax, pk in zip(axes, POCKETS):
        ax.axvline(0, color=INK, lw=1.0, zorder=1)
        for s, (probe, plab, c) in enumerate(PROBES):
            off = (s - 0.5) * 2 * dy
            sub = t[(t.pocket == PLABEL[pk]) & (t.probe == plab)].set_index("measure")
            for yi, (_, mlab) in zip(ypos, MEAS):
                r = sub.loc[mlab]
                y = yi + off
                ax.plot([r.q1, r.q3], [y, y], color=c, lw=2.0, solid_capstyle="round",
                        alpha=0.55, zorder=2)
                ax.plot(r["median"], y, "o", ms=6, color=c, mec=SURFACE, mew=1.0, zorder=3)
                if r.sig:
                    ax.text(r.q3 + 1.5, y, r.sig, fontsize=7.5, color=c, va="center", ha="left")
        n = t[(t.pocket == PLABEL[pk])].groupby("probe").n.max()
        ax.set_title(f"{PLABEL[pk]}  (n = {n['Ethanol']}, {n['Phenol']})", pad=10)
        ax.set_xlabel("Relative closeness to Holo (%)")
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)

    axes[0].set_yticks(ypos, [m for _, m in MEAS])
    axes[0].set_ylim(ypos.min() - 0.6, ypos.max() + 0.6)
    lo, hi = t.q1.min(), t.q3.max()
    axes[0].set_xlim(lo - 4, hi + 9)
    handles = [plt.Line2D([], [], marker="o", ls="-", lw=2, color=c, mec=SURFACE, label=l)
               for _, l, c in PROBES]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.09),
               ncol=2, fontsize=9, labelcolor=INK2, handlelength=1.8)

    fig.text(0.5, -0.03, "Point: median across systems of the relative closeness to Holo, "
             "(d_Apo − d_Holo) / max(d_Apo, d_Holo) × 100, after averaging over the models of each\nsystem and "
             "probe; bar: interquartile range. Positive values mean the model is closer to the Holo crystal than to "
             "the Apo one. Stars: Wilcoxon signed-rank\ntest against 0 (* p < 0.05, ** p < 0.01, *** p < 0.001). "
             "Models with the probe on the crystallographic ligand; one probe copy; Boltz-2 sample 0.",
             ha="center", va="top", fontsize=7.5, color=MUTED, linespacing=1.5)

    fig.savefig(OUT / "figS_conformational_forest.png")
    print(f"\n{OUT}/figS_conformational_forest.png")


if __name__ == "__main__":
    main()

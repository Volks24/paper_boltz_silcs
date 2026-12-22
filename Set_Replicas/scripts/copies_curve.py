#!/usr/bin/env python3
"""Figura: deteccion del sitio segun el numero de copias de sonda, una linea por sonda.

Mismos datos que la Tabla 1 (t04_any_copy_pooled_common): pares caso-sonda comunes a todas
las concentraciones, Boltz sample 0, apo y holo juntos, acierto = al menos 1 copia con un
atomo pesado a <= 2.5 A del ligando del cristal.

Toma las concentraciones que haya en results_{apo,holo}/sweep/, asi que cuando entren x7 y
x10 la figura las incluye sola (ojo: "comun" pasa a ser la interseccion de todas).

  python scripts/copies_curve.py                 # todas las concentraciones disponibles
  python scripts/copies_curve.py --concs 1 3 5   # solo algunas
  python scripts/copies_curve.py --subset all    # sin restringir a los pares comunes

Salidas (results_paper/): fig_copies_curve.png y fig_copies_curve.csv
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from summary_tables import SETS, pick, probe_order, sweep  # noqa: E402

# Paleta de referencia (skill dataviz), modo claro; slots categoricos 1-8 en orden fijo.
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 9, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def rates(subset, concs):
    """% de acierto y n por sonda x concentracion, apo + holo sumados (como la Tabla 1)."""
    d = pd.concat([pick(sweep(s), subset=subset, level="prediction", samples="model_0", pocket="all")
                   for s, _ in SETS])
    if concs:
        d = d[d.conc.isin(concs)]
    g = d.groupby(["probe", "conc"])[["n_hit", "n"]].sum()
    pct = (100 * g.n_hit / g.n).unstack("conc")
    return pct.reindex(probe_order()), g.n.unstack("conc").reindex(probe_order())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subset", default="common", choices=["common", "all"])
    ap.add_argument("--concs", type=int, nargs="*", default=None)
    args = ap.parse_args()

    pct, n = rates(args.subset, args.concs)
    x = list(pct.columns)
    print(f"concentraciones: {x}\n" + pct.round(1).to_string())

    fig, ax = plt.subplots(figsize=(5.4, 4.0))

    for i, probe in enumerate(pct.index):
        y = pct.loc[probe]
        is_all = probe == "all"
        ax.plot(x, y, marker="o", ms=4.5, lw=2.2 if is_all else 1.6, zorder=4 if is_all else 3,
                color=INK if is_all else SERIES[i], ls="--" if is_all else "-",
                label="All probes" if is_all else probe.capitalize(),
                markeredgecolor=SURFACE, markeredgewidth=0.8)

    ax.set_xlabel("Probe copies in the prediction")
    ax.set_ylabel("Predictions with ≥ 1 copy on the site (%)")
    ax.set_xticks(x)
    ax.set_xlim(x[0] - 0.3, x[-1] + 0.3)
    ax.set_ylim(5 * np.floor(pct.min().min() / 5) - 2, 5 * np.ceil(pct.max().max() / 5) + 2)
    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)
    h, lab = ax.get_legend_handles_labels()
    order = sorted(range(len(lab)), key=lambda i: -pct.iloc[i, -1])
    ax.legend([h[i] for i in order], [lab[i] for i in order], loc="center left",
              bbox_to_anchor=(1.02, 0.5), fontsize=8, labelcolor=INK2, handlelength=1.6)

    sub = ("case–probe pairs common to all copy numbers" if args.subset == "common" else "all predictions")
    ax.set_title("Site detection vs number of probe copies", pad=10)
    fig.text(0.5, -0.04, f"Hit: ≥ 1 probe copy with a heavy atom ≤ 2.5 Å from a crystal-ligand heavy atom. "
             f"Boltz sample 0, apo + holo pooled;\n{sub} ({int(n.loc['all'].iloc[0]):,} predictions per point, "
             f"{int(n.drop(index='all').iloc[:, 0].min())}–{int(n.drop(index='all').iloc[:, 0].max())} per probe).",
             ha="center", va="top", fontsize=7.5, color=MUTED, linespacing=1.5)

    out = ROOT / "results_paper" / "fig_copies_curve"
    pct.join(n, rsuffix="_n").to_csv(f"{out}.csv", float_format="%.1f")
    fig.savefig(f"{out}.png")
    print(f"\n{out.relative_to(ROOT)}.png")


if __name__ == "__main__":
    main()

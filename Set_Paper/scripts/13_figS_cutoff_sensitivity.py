#!/usr/bin/env python3
"""Figura S3 del SI enviado (seccion S2): sensibilidad de la deteccion del sitio al cutoff de distancia.

Muestra que el umbral de 2.5 A no fue elegido de forma arbitraria: la tasa de deteccion
como funcion del cutoff tiene una meseta que empieza antes de 2.5 A, de modo que mover
el umbral un par de decimas no cambia las conclusiones.

Se usa el SET COMUN (Set_Paper/results_common/common_pairs.csv): pares caso-sonda con
prediccion que pasa el QC en x1, x3 y x5. Boltz sample 0, apo + holo agrupados.
Para cada cutoff c, una prediccion cuenta como acierto si la menor distancia atomo pesado
sonda - atomo pesado del ligando cristalografico es <= c (columna best_min_dist_xN).

  python scripts/13_figS_cutoff_sensitivity.py

Salidas (Set_Paper/results_paper/):
  figS_cutoff_sensitivity.png   dos paneles: por tipo de bolsillo y por sonda
  figS_cutoff_sensitivity.csv   curvas completas (una fila por cutoff)
  tableS_cutoff_sensitivity.csv tasas en los cutoffs de referencia
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
COMMON = PAPER / "results_common" / "common_pairs.csv"
OUT = PAPER / "results_paper"

POCKETS = ["rigid", "flexible", "cryptic"]
CUT = 2.5                                  # el umbral usado en todo el trabajo
GRID = np.round(np.arange(0.5, 10.001, 0.1), 2)
REF_CUTS = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
COPIES = 1                                 # las curvas principales, con 1 copia

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID_C, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
POCKET_C = {"rigid": "#1baf7a", "flexible": "#2a78d6", "cryptic": "#6250d6"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 9, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID_C, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def curve(dist):
    """Tasa de deteccion (%) para cada cutoff de la grilla."""
    d = dist.to_numpy()
    d = d[~np.isnan(d)]
    return 100 * np.searchsorted(np.sort(d), GRID, side="right") / len(d), len(d)


def main():
    d = pd.read_csv(COMMON)
    d = d[d.pocket.isin(POCKETS)]
    col = f"best_min_dist_x{COPIES}"

    curves, ns = {}, {}
    curves["All probes"], ns["All probes"] = curve(d[col])
    for p in POCKETS:
        curves[p], ns[p] = curve(d.loc[d.pocket.eq(p), col])
    for probe in sorted(d.probe.unique()):
        curves[probe], ns[probe] = curve(d.loc[d.probe.eq(probe), col])

    out = pd.DataFrame(curves, index=pd.Index(GRID, name="cutoff_A"))
    OUT.mkdir(exist_ok=True)
    out.to_csv(OUT / "figS_cutoff_sensitivity.csv", float_format="%.2f")

    ref = out.loc[REF_CUTS].T
    ref.columns = [f"{c} A" for c in REF_CUTS]
    ref.insert(0, "n", pd.Series(ns))
    ref.to_csv(OUT / "tableS_cutoff_sensitivity.csv", float_format="%.1f")
    print("Tasa de deteccion (%) por cutoff:\n")
    print(ref.round(1).to_string())

    at = dict(zip(GRID, out["All probes"]))
    print(f"\nTodas las sondas: {at[2.0]:.1f} % a 2.0 A, {at[2.5]:.1f} % a 2.5 A, "
          f"{at[3.0]:.1f} % a 3.0 A, {at[4.0]:.1f} % a 4.0 A")
    print(f"Pendiente media 2.0-3.0 A: {(at[3.0] - at[2.0]):.1f} puntos por A")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))

    ax = axes[0]
    for p in POCKETS:
        ax.plot(GRID, curves[p], lw=1.8, color=POCKET_C[p], label=f"{p.capitalize()} (n = {ns[p]:,})")
    ax.plot(GRID, curves["All probes"], lw=2.4, ls="--", color=INK, zorder=4,
            label=f"All pockets (n = {ns['All probes']:,})")
    ax.set_title("By pocket type", pad=10)
    ax.legend(loc="lower right", fontsize=8, labelcolor=INK2, handlelength=1.8)

    ax = axes[1]
    final = {p: curves[p][np.searchsorted(GRID, CUT)] for p in sorted(d.probe.unique())}
    for i, probe in enumerate(sorted(final, key=final.get, reverse=True)):
        ax.plot(GRID, curves[probe], lw=1.5, color=SERIES[i % len(SERIES)], label=probe.capitalize())
    ax.set_title("By probe", pad=10)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8,
              labelcolor=INK2, handlelength=1.6)

    for ax, tag in zip(axes, "AB"):
        ax.axvline(CUT, color=MUTED, lw=1.0, ls=":", zorder=1)
        ax.annotate(f"{CUT} Å", xy=(CUT, 2), xytext=(CUT + 0.25, 2), fontsize=7.5,
                    color=MUTED, va="bottom")
        ax.set_xlabel("Probe–ligand distance cutoff (Å)")
        ax.set_xlim(GRID[0], GRID[-1])
        ax.set_ylim(0, 100)
        ax.set_xticks(range(1, 11))
        ax.set_axisbelow(True)
        ax.grid(axis="x", visible=False)
        ax.text(-0.13, 1.06, tag, transform=ax.transAxes, fontsize=12, fontweight="bold", color=INK)
    axes[0].set_ylabel("Predictions with a probe on the site (%)")

    fig.text(0.5, -0.06, "A prediction counts as a hit when a probe heavy atom lies within the cutoff of a "
             "crystal-ligand heavy atom, after Cα\nsuperposition on the holo crystal. One probe copy per run; "
             "Boltz-2 sample 0; apo and holo sequences pooled; common set.",
             ha="center", va="top", fontsize=7.5, color=MUTED, linespacing=1.5)

    fig.savefig(OUT / "figS_cutoff_sensitivity.png")
    print(f"\n{OUT}/figS_cutoff_sensitivity.png")


if __name__ == "__main__":
    main()

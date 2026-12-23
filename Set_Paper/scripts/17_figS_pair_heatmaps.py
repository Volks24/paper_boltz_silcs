#!/usr/bin/env python3
"""Figura S6 del SI enviado (seccion S4): complementariedad entre pares de sondas, como heatmaps.

Reemplaza la lectura de la tabla de 28 pares por dos matrices 8x8:

Panel A - Deteccion absoluta (%). Fuera de la diagonal, el par acierta si acierta alguna de
  las dos sondas; en la diagonal, la sonda sola.

Panel B - Ganancia de complementariedad (puntos porcentuales) sobre la MEJOR sonda del par.
  En la diagonal va el control de dos muestras de la MISMA sonda (muestras 0 y 1 de Boltz):
  mide cuanto se gana por tener un segundo intento sin cambiar la quimica. El exceso del
  valor fuera de la diagonal sobre el de la diagonal es la complementariedad quimica real,
  separada del simple efecto de intentar dos veces.

Datos de scripts/07_probe_combos.py (results_paper/tableS_probe_pairs.csv): clasificacion
nueva, QC de config, corte 2.5 A, Boltz sample 0, 1 copia, apo + holo juntos; para cada par
solo los casos en que se corrieron ambas sondas.

  python scripts/17_figS_pair_heatmaps.py

Salidas (Set_Paper/results_paper/):
  figS_pair_heatmaps.png
  figS_pair_gain_matrix.csv
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
SRC = PAPER / "results_paper" / "tableS_probe_pairs.csv"
OUT = PAPER / "results_paper"

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
AXIS, SURFACE = "#c3c2b7", "#fcfcfb"
GREENS = LinearSegmentedColormap.from_list("g", ["#f4faf3", "#d6efd2", "#b4e0ac", "#8ecd85", "#4f9e48"])
BLUES = LinearSegmentedColormap.from_list("b", ["#f5f8fc", "#d9e7f7", "#a9c9ee", "#6ea3de", "#2a6bb5"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 9, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def main():
    d = pd.read_csv(SRC)
    single = {r.Probes: r.all for r in d[d.kind == "single"].itertuples()}
    x2 = {r.Probes.replace(" ×2 samples", ""): r.all for r in d[d.kind == "x2"].itertuples()}
    probes = sorted(single, key=single.get, reverse=True)
    n = len(probes)

    absm = np.full((n, n), np.nan)
    gain = np.full((n, n), np.nan)
    for i, p in enumerate(probes):
        absm[i, i] = single[p]
        gain[i, i] = x2[p] - single[p]
    for r in d[d.kind == "pair"].itertuples():
        a, b = [x.strip() for x in r.Probes.split("+")]
        i, j = probes.index(a), probes.index(b)
        absm[i, j] = absm[j, i] = r.all
        gain[i, j] = gain[j, i] = r.gain

    pd.DataFrame(gain, index=probes, columns=probes).round(2).to_csv(OUT / "figS_pair_gain_matrix.csv")

    off = ~np.eye(n, dtype=bool)
    print("Deteccion absoluta: diagonal (sonda sola) %.1f-%.1f, pares %.1f-%.1f"
          % (np.diag(absm).min(), np.diag(absm).max(), absm[off].min(), absm[off].max()))
    print("Ganancia: diagonal (2 muestras misma sonda) %.1f-%.1f pp, media %.1f"
          % (np.diag(gain).min(), np.diag(gain).max(), np.diag(gain).mean()))
    print("Ganancia: pares distintos %.1f-%.1f pp, media %.1f"
          % (gain[off].min(), gain[off].max(), gain[off].mean()))
    print("\nMejores pares por ganancia:")
    idx = np.dstack(np.unravel_index(np.argsort(-np.where(off, gain, -np.inf), axis=None), gain.shape))[0]
    seen = set()
    for i, j in idx:
        if (j, i) in seen or i == j:
            continue
        seen.add((i, j))
        print(f"  {probes[i]} + {probes[j]:16s} {absm[i, j]:5.1f} %  gain {gain[i, j]:+5.1f} pp")
        if len(seen) == 6:
            break

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))
    fig.subplots_adjust(wspace=0.62)
    labels = [p.capitalize() for p in probes]

    for ax, m, cmap, title, unit in (
            (axes[0], absm, GREENS, "Detection rate of the probe pair", "%"),
            (axes[1], gain, BLUES, "Gain over the better probe of the pair", "pp")):
        vmin, vmax = np.nanmin(m), np.nanmax(m)
        im = ax.imshow(m, cmap=cmap, vmin=vmin, vmax=vmax)
        for i in range(n):
            for j in range(n):
                v = m[i, j]
                strong = (v - vmin) / (vmax - vmin) > 0.62
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8,
                        color=SURFACE if strong else INK2,
                        fontweight="bold" if i == j else "normal")
        for i in range(n):
            ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False,
                                       edgecolor=INK, linewidth=1.6, zorder=5))
        ax.set_xticks(range(n), labels, rotation=45, ha="right")
        ax.set_yticks(range(n), labels)
        ax.set_title(title, pad=10)
        ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
        ax.grid(which="minor", color=SURFACE, linewidth=1.4)
        ax.tick_params(which="minor", length=0)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label(unit, color=INK2)
        cb.outline.set_edgecolor(AXIS)

    for ax, tag in zip(axes, "AB"):
        ax.text(-0.30, 1.06, tag, transform=ax.transAxes, fontsize=12, fontweight="bold", color=INK)

    fig.text(0.5, -0.10, "A pocket counts as detected when at least one of the two probes places a heavy atom within "
             "2.5 Å of a crystal-ligand heavy atom,\nafter Cα superposition on the holo crystal. Boxed diagonal: "
             "in (A) the probe on its own; in (B) the gain obtained by taking two\nBoltz-2 samples of the same probe "
             "instead of one, that is, a second attempt with no change of chemistry. One probe copy per run;\n"
             "all available predictions; apo and holo sequences pooled; rigid, flexible and cryptic pockets.",
             ha="center", va="top", fontsize=7.5, color=MUTED, linespacing=1.5)

    fig.savefig(OUT / "figS_pair_heatmaps.png")
    print(f"\n{OUT}/figS_pair_heatmaps.png")


if __name__ == "__main__":
    main()

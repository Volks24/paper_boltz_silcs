#!/usr/bin/env python3
"""Union de sondas: cuanto cubre un conjunto de sondas, en sitio y en interacciones.

Dos metricas, las dos con seleccion greedy (en cada paso se agrega la sonda que mas sube
el valor global) y 1 copia por corrida, apo y holo juntos:

  Deteccion del sitio   casos en los que alguna sonda del conjunto quedo sobre el ligando.
                        Sale de results_paper/summary/t25_best_k_probes.csv (summary_tables.py).

  Cobertura de interacciones  posiciones de interaccion del cristal cubiertas por alguna sonda
                        del conjunto. Una posicion es un atomo/centroide del ligando que hace
                        interacciones de algun tipo que al menos una de las 8 sondas representa;
                        varias interacciones en el mismo atomo cuentan una vez. Se cubre si algun
                        grupo funcional del tipo correspondiente quedo a < match_distance.
                        OJO: el denominador es fijo (todas las posiciones), no la capacidad de
                        cada sonda como en la %TI de la t17b. Por eso los valores no son
                        comparables con esa tabla: aca una sonda sola da ~9 % y alla ~24 %.
                        El denominador fijo es lo que hace que la curva sea monotona en k.

Entrada: results_<apo|holo>/hotspots_extended/x1/matches_real.csv.gz (paso 7).
Salidas (results_paper/summary/): t26_union_interactions.csv, t26_union_single.csv,
                                  fig_probe_union.png

Uso: python scripts/probe_union.py [--conc x1]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_paper" / "summary"
SETS = ["apo", "holo"]
POCKETS = ["rigid", "flexible", "cryptic"]
LABELS = {"rigid": "Rigid", "flexible": "Flexible", "cryptic": "Cryptic", "all": "All pockets"}

# Paleta de referencia (skill dataviz), modo claro. Misma que 04_confidence_plots.py.
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
COLOR = {"rigid": "#2a78d6", "flexible": "#eb6834", "cryptic": "#1baf7a"}
# 'all' no es una cuarta categoria sino la linea de referencia: neutro + trazo punteado.

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 9, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def load_positions(conc):
    """Una fila por (caso, posicion, sonda): si esa sonda cubrio esa posicion."""
    d = []
    for s in SETS:
        f = ROOT / f"results_{s}" / "hotspots_extended" / conc / "matches_real.csv.gz"
        t = pd.read_csv(f, usecols=["case_id", "pocket", "pos", "probe", "found"])
        t["case"] = s + "|" + t.case_id          # apo y holo son observaciones separadas
        d.append(t)
    d = pd.concat(d, ignore_index=True)
    return d.groupby(["case", "pocket", "pos", "probe"], as_index=False).found.max()


def coverage(d, allpos, probes):
    """% de posiciones cubiertas por alguna sonda del conjunto, global y por bolsillo."""
    hit = set(map(tuple, d[d.probe.isin(probes) & d.found][["case", "pos"]].drop_duplicates().values))
    cov = allpos.assign(hit=[(c, p) in hit for c, p in zip(allpos.case, allpos.pos)])
    out = {p: round(100 * cov[cov.pocket == p].hit.mean(), 1) for p in POCKETS}
    out["all"] = round(100 * cov.hit.mean(), 1)
    return out


def greedy(d):
    """Mejor conjunto de k sondas para la cobertura de interacciones."""
    allpos = d[["case", "pos", "pocket"]].drop_duplicates(["case", "pos"])
    probes = sorted(d.probe.unique())
    chosen, rows = [], []
    for k in range(1, len(probes) + 1):
        cands = [(coverage(d, allpos, chosen + [p]), p) for p in probes if p not in chosen]
        cov, p = max(cands, key=lambda c: c[0]["all"])
        chosen.append(p)
        prev = rows[-1]["all"] if rows else 0
        rows.append(dict(k=k, added=p, probes=" + ".join(chosen),
                         gain=round(cov["all"] - prev, 1), **cov))
    singles = pd.DataFrame([dict(probe=p, **coverage(d, allpos, [p])) for p in probes])
    return pd.DataFrame(rows), singles.sort_values("all", ascending=False), len(allpos)


def panel(ax, t, title, subtitle):
    for p in POCKETS:
        ax.plot(t.k, t[p], color=COLOR[p], lw=2, marker="o", ms=5,
                markeredgecolor=SURFACE, markeredgewidth=1.2, label=LABELS[p], zorder=3)
    ax.plot(t.k, t["all"], color=INK2, lw=1.6, ls="--", marker="o", ms=4,
            markeredgecolor=SURFACE, markeredgewidth=1, label=LABELS["all"], zorder=4)
    # etiquetas directas al final de cada curva (exigidas por el contraste de la paleta),
    # separadas verticalmente para que no se pisen entre si
    ends = sorted(((t[p].iloc[-1], p) for p in POCKETS + ["all"]), reverse=True)
    ys, gap = [], 4.2
    for v, _ in ends:
        ys.append(v if not ys else min(v, ys[-1] - gap))
    for (v, p), y in zip(ends, ys):
        ax.annotate(f"{v:.0f}%", (t.k.iloc[-1], y), xytext=(7, 0), textcoords="offset points",
                    va="center", fontsize=8, color=COLOR.get(p, INK2))
    ax.set_title(title, loc="left", pad=24)
    ax.text(0, 1.015, subtitle, transform=ax.transAxes, fontsize=8, color=MUTED, va="bottom")
    ax.set_xlabel("Number of probes in the set")
    ax.set_xticks(range(1, len(t) + 1))
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlim(0.7, len(t) + 1.1)
    ax.grid(axis="x", visible=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conc", default="x1")
    args = ap.parse_args()

    d = load_positions(args.conc)
    ti, singles, n_pos = greedy(d)
    ti.to_csv(OUT / "t26_union_interactions.csv", index=False)
    singles.to_csv(OUT / "t26_union_single.csv", index=False)
    print(f"{d.case.nunique()} casos, {n_pos} posiciones de interaccion\n")
    print(ti[["k", "added", "all"] + POCKETS + ["gain"]].to_string(index=False), "\n")

    site = pd.read_csv(OUT / "t25_best_k_probes.csv")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
    panel(axes[0], site, "Binding site detection",
          "Cases with a probe on the crystal ligand")
    panel(axes[1], ti, "Interaction coverage",
          f"Crystal interaction positions reproduced (n = {n_pos:,})")
    axes[0].set_ylabel("% covered by at least one probe of the set")
    axes[1].legend(loc="upper left", bbox_to_anchor=(0.02, 1.0), fontsize=8, labelcolor=INK2)
    fig.subplots_adjust(wspace=0.18)
    fig.savefig(OUT / "fig_probe_union.png")
    plt.close(fig)
    print(f"-> {OUT / 'fig_probe_union.png'}")


if __name__ == "__main__":
    main()

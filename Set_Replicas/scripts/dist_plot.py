#!/usr/bin/env python3
"""Figura: distribucion de la distancia minima sonda-ligando por copia, apo vs holo.

Usa results_{apo,holo}/probe_copies.csv y probe_runs.csv (paso 3) con el QC de
config/apo.yaml (mismo filtro que sweep_hits.py) y la muestra 0 de Boltz.

  A  histograma (eje x logaritmico) de todas las sondas, apo vs holo, con el corte de acierto
  B  lo mismo por sonda (paneles chicos), ordenadas por % de acierto

Salidas (results_paper/):
  fig_probe_ligand_distance_x<conc>.png   (+ .csv con los conteos por intervalo)
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# Paleta de referencia (skill dataviz), modo claro; slots categoricos 1-2 (validados).
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
SET_COLOR = {"apo": "#2a78d6", "holo": "#eb6834"}
SET_LABEL = {"apo": "Apo sequence", "holo": "Holo sequence"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 9, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})

XMIN, XMAX = 0.1, 60.0
BINS = np.logspace(np.log10(XMIN), np.log10(XMAX), 37)          # panel A
BINS_SMALL = np.logspace(np.log10(XMIN), np.log10(XMAX), 19)    # panel B (~200 copias por sonda)


def load(s, qc, conc):
    res = ROOT / f"results_{s}"
    r = pd.read_csv(res / "probe_runs.csv")
    st = pd.read_csv(res / "reference_sites.csv")
    good = set(st[st.lig_match.isin(qc["lig_match_ok"])].case_id)
    r = r[(r.status == "ok") & r.case_id.isin(good) & (r.align_rmsd <= qc["max_align_rmsd"])
          & (r.seq_identity >= qc["min_seq_identity"]) & (r.model == 0) & (r.conc == conc)]
    c = pd.read_csv(res / "probe_copies.csv").merge(r[["run", "model", "case_id", "probe"]], on=["run", "model"])
    return c.assign(set=s, d=c.min_dist.clip(XMIN, XMAX))


def hist_pct(d, bins=BINS):
    h, _ = np.histogram(d, bins)
    return 100 * h / len(d)


def draw(ax, data, cut, bins=BINS):
    for s in ("apo", "holo"):
        d = data[data.set == s].d
        if len(d):
            ax.stairs(hist_pct(d, bins), bins, color=SET_COLOR[s], lw=2, baseline=None,
                      label=f"{SET_LABEL[s]} (n = {len(d):,} copies)")
    ax.axvline(cut, color=INK2, lw=1, ls="--", zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(XMIN, XMAX)
    ax.minorticks_off()
    ax.grid(axis="x", visible=False)
    ax.set_ylim(bottom=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conc", type=int, default=1, help="copias de sonda (1, 3 o 5)")
    ap.add_argument("--cutoff", type=float, default=2.5)
    args = ap.parse_args()
    qc = yaml.safe_load(open(ROOT / "config" / "apo.yaml"))["qc"]
    data = pd.concat([load(s, qc, args.conc) for s in ("apo", "holo")])
    cut = args.cutoff
    out = ROOT / "results_paper"
    out.mkdir(exist_ok=True)

    order = (data.assign(hit=data.min_dist <= cut).groupby("probe").hit.mean()
             .sort_values(ascending=False).index.tolist())

    fig = plt.figure(figsize=(10, 9.0))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.4, 1, 1], hspace=0.78, wspace=0.12,
                          top=0.88, bottom=0.09, left=0.07, right=0.98)

    # A: todas las sondas
    ax = fig.add_subplot(gs[0, :])
    draw(ax, data, cut)
    ax.set_xticks([0.1, 0.3, 1, 2.5, 5, 10, 30, 60], ["0.1", "0.3", "1", "2.5", "5", "10", "30", "≥60"])
    ymax = ax.get_ylim()[1] * 1.12
    ax.set_ylim(0, ymax)
    ax.text(cut * 1.07, ymax * 0.98, f"hit cutoff ({cut:g} Å)", fontsize=8, color=INK2, va="top")
    summary = "\n".join(
        f"{SET_LABEL[s].split()[0]}: {100 * (d <= cut).mean():.1f}% ≤ {cut:g} Å,  {100 * (d >= 10).mean():.1f}% ≥ 10 Å"
        for s, d in ((s, data[data.set == s].min_dist) for s in ("apo", "holo")))
    ax.text(0.995, 0.98, summary, transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK2,
            linespacing=1.5)
    ax.set_ylabel("% of probe copies")
    ax.set_xlabel("min. probe–ligand heavy-atom distance (Å, log scale)")
    ax.set_title("A   All probes", loc="left", fontweight="bold")

    # B: por sonda, misma escala para comparar formas
    probe_max = max(hist_pct(g.d, BINS_SMALL).max() for _, g in data.groupby(["probe", "set"]))
    axes = []
    for i, probe in enumerate(order):
        a = fig.add_subplot(gs[1 + i // 4, i % 4], sharey=axes[0] if axes else None)
        axes.append(a)
        g = data[data.probe == probe]
        draw(a, g, cut, bins=BINS_SMALL)
        a.set_ylim(0, probe_max * 1.08)
        a.set_xticks([0.3, 1, 3, 10, 30], ["0.3", "1", "3", "10", "30"])
        hits = " / ".join(f"{100 * (g[g.set == s].min_dist <= cut).mean():.0f}%" for s in ("apo", "holo"))
        a.set_title(f"{probe.capitalize()}   {hits}", loc="left", fontsize=9.5)
        if i % 4:
            a.tick_params(labelleft=False)
        else:
            a.set_ylabel("% of copies")
        if i >= 4:
            a.set_xlabel("distance (Å)")
    axes[0].text(0, 1.32, f"B   By probe (hit rate ≤ {cut:g} Å, apo / holo)", transform=axes[0].transAxes,
                 fontsize=10, fontweight="bold", va="bottom")

    cop = f"{args.conc} probe cop{'y' if args.conc == 1 else 'ies'}"
    fig.suptitle(f"Where Boltz places each probe copy relative to the crystal ligand ({cop})",
                 x=0.07, y=0.985, ha="left", fontsize=11.5, fontweight="bold")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", ncol=2, fontsize=9,
               bbox_to_anchor=(0.062, 0.955))
    fig.text(0.07, 0.015, f"Boltz sample 0, after quality control. Distance after Cα superposition on the holo "
                          f"crystal; values < {XMIN:g} Å and ≥ {XMAX:g} Å are pooled in the end bins.",
             fontsize=7.5, color=INK2)
    name = f"fig_probe_ligand_distance_x{args.conc}"
    fig.savefig(out / f"{name}.png", bbox_inches=None)
    plt.close(fig)

    rows = []
    for (s, probe), g in list(data.groupby(["set", "probe"])) + [((s, "all"), data[data.set == s])
                                                                  for s in ("apo", "holo")]:
        h, _ = np.histogram(g.d, BINS)
        rows += [dict(set=s, probe=probe, bin_low=lo, bin_high=hi, n_copies=int(n), pct=100 * n / len(g))
                 for lo, hi, n in zip(BINS[:-1], BINS[1:], h)]
    pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False, float_format="%.3f")
    print(f"-> {out / name}.png")


if __name__ == "__main__":
    main()

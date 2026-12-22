#!/usr/bin/env python3
"""Histogramas del pLDDT de la sonda separando aciertos (TP) de fallos (FP).

Es la vista cruda de lo que resume el AUC: si las dos distribuciones estuvieran separadas,
un umbral de pLDDT distinguiria perfectamente; cuanto mas se solapan, menos sirve la metrica.

  A  copias que caen sobre el ligando del cristal (<= cut A)   -> TP
  B  copias que no                                             -> FP

Mismo QC que sweep_hits.py, muestra 0 de Boltz, apo y holo juntos.

  python scripts/plddt_hist.py --probe ethanol --conc 1
  python scripts/plddt_hist.py --probe ethanol --conc 1 --metric probe_pae
  python scripts/plddt_hist.py --conc 1                    # todas las sondas juntas

Salidas (results_paper/): fig_<metrica>_hist[_x<conc>][_<sonda>].png y su .csv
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
from plddt_threshold import INK, INK2, METRICS, MUTED, S1, S2, SURFACE, copies  # noqa: E402

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 9, "text.color": INK,
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 9.5,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def auc(score, label):
    """AUC (Mann-Whitney) con empates promediados."""
    from scipy.stats import rankdata
    npos = int(label.sum())
    nneg = len(label) - npos
    if not npos or not nneg:
        return np.nan
    r = rankdata(score)
    return float((r[label].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def multi(c, args):
    """Un panel por numero de copias, con TP y FP superpuestos y normalizados en cada uno.

    Mismos bins y mismo eje y en los tres paneles: la pregunta es si las dos distribuciones
    se separan mas al agregar copias, y eso no se lee si cada panel tiene su propia escala.
    """
    xlab, mname, higher = METRICS[args.metric]
    xlab = xlab.replace(" threshold", "")
    c = c[c.conc.isin(args.concs)]
    if c.empty:
        sys.exit("no quedaron copias con esos filtros")
    bins = np.linspace(*np.percentile(c[args.metric].to_numpy(float), [0.5, 99.5]), args.bins + 1)

    n = len(args.concs)
    fig, axes = plt.subplots(n, 1, figsize=(5.8, 2.25 * n), sharex=True, sharey=True)
    rows = []
    for ax, conc, letter in zip(np.atleast_1d(axes), args.concs, "ABCDEFGH"):
        d = c[c.conc == conc]
        v = d[args.metric].to_numpy(float)
        hit = d.hit.to_numpy(bool)
        a = auc(v if higher else -v, hit)
        for mask, color, lab in ((~hit, S2, "Off the site (FP)"), (hit, S1, "On the site (TP)")):
            x = v[mask]
            if not len(x):
                continue
            w = np.ones_like(x) / len(x) * 100
            ax.hist(x, bins, weights=w, color=color, alpha=0.6, edgecolor=SURFACE, linewidth=0.5)
            ax.hist(x, bins, weights=w, histtype="step", color=color, linewidth=1.8,
                    label=f"{lab}  n = {len(x):,}")
            ax.axvline(np.median(x), color=color, lw=1.3, ls="--")
            nn, edges = np.histogram(x, bins)
            rows.append(pd.DataFrame({"conc": conc, "class": lab, "bin_lo": edges[:-1],
                                      "bin_hi": edges[1:], "n": nn, "pct": 100 * nn / len(x)}))
        ax.set_title(f"{letter}   {conc} cop{'y' if conc == 1 else 'ies'} per prediction"
                     f"   ·   {len(d):,} copies   ·   AUC = {a:.2f}", loc="left", pad=6)
        ax.set_ylabel("Share of group (%)")
        ax.set_axisbelow(True)
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper right", fontsize=8, labelcolor=INK2, handlelength=1.6)
    np.atleast_1d(axes)[-1].set_xlabel(xlab)

    what = args.probe.capitalize() if args.probe else "all probes"
    sub = " · common pairs" if args.subset == "common" else ""
    fig.suptitle(f"Probe {mname} of copies that hit vs miss the site — {what}{sub}",
                 x=0.01, ha="left", fontsize=10.5, y=1.0)
    fig.text(0.5, -0.01,
             f"On the site: a probe heavy atom ≤ {args.cut:g} Å from a crystal-ligand heavy atom. "
             f"Boltz sample 0, apo + holo pooled.\nEach curve normalised to its own total (the n "
             f"changes a lot between panels); dashed: median of each group.\nSame bins and same y "
             f"scale in every panel, so the overlap can be compared across copy numbers.",
             ha="center", va="top", fontsize=7.5, color=MUTED, linespacing=1.5)
    fig.subplots_adjust(hspace=0.3)

    suf = (f"_{args.probe}" if args.probe else "") + "_x" + "".join(str(k) for k in args.concs)
    suf += "_common" if args.subset == "common" else ""
    od = ROOT / args.out_dir
    od.mkdir(parents=True, exist_ok=True)
    out = od / f"fig_{args.metric}_hist{suf}"
    pd.concat(rows, ignore_index=True).to_csv(f"{out}.csv", index=False, float_format="%.2f")
    fig.savefig(f"{out}.png")
    print(f"{len(c):,} copias | {out.relative_to(ROOT)}.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", default=None, help="una sonda (por defecto, todas juntas)")
    ap.add_argument("--conc", type=int, default=None, choices=[1, 3, 5])
    ap.add_argument("--concs", type=int, nargs="+", default=None, choices=[1, 3, 5],
                    help="un panel por nº de copias, TP y FP superpuestos (ignora --conc/--overlay)")
    ap.add_argument("--metric", default="probe_plddt", choices=list(METRICS))
    ap.add_argument("--subset", default="all", choices=["all", "common"])
    ap.add_argument("--cut", type=float, default=2.5)
    ap.add_argument("--bins", type=int, default=30)
    ap.add_argument("--out-dir", default="results_paper", help="carpeta de salida")
    ap.add_argument("--overlay", action="store_true",
                    help="las dos distribuciones en un solo panel, cada una normalizada a su total")
    args = ap.parse_args()

    c = copies(args.cut, args.subset).dropna(subset=[args.metric])
    if args.probe:
        c = c[c.probe == args.probe]
    if args.concs:
        multi(c, args)
        return
    if args.conc:
        c = c[c.conc == args.conc]
    if c.empty:
        sys.exit("no quedaron copias con esos filtros")

    xlab, mname, higher = METRICS[args.metric]
    xlab = xlab.replace(" threshold", "")
    v = c[args.metric].to_numpy(float)
    hit = c.hit.to_numpy(bool)
    a = auc(v if higher else -v, hit)
    bins = np.linspace(*np.percentile(v, [0.5, 99.5]), args.bins + 1)

    rows = []
    if args.overlay:
        fig, ax = plt.subplots(figsize=(5.8, 3.4))
        for mask, color, lab in ((~hit, S2, "Off the site (FP)"), (hit, S1, "On the site (TP)")):
            x = v[mask]
            w = np.ones_like(x) / len(x) * 100
            ax.hist(x, bins, weights=w, color=color, alpha=0.6, edgecolor=SURFACE, linewidth=0.5)
            ax.hist(x, bins, weights=w, histtype="step", color=color, linewidth=1.8,
                    label=f"{lab}  n = {len(x):,}")
            n, edges = np.histogram(x, bins)
            rows.append(pd.DataFrame({"class": lab, "bin_lo": edges[:-1], "bin_hi": edges[1:], "n": n,
                                      "pct": 100 * n / len(x)}))
            ax.axvline(np.median(x), color=color, lw=1.3, ls="--")
        ax.set_xlabel(xlab)
        ax.set_ylabel("Share of each group (%)")
        ax.set_axisbelow(True)
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper right", fontsize=8.5, labelcolor=INK2, handlelength=1.6)
        ax.text(0.015, 0.97, "dashed: median of each group", transform=ax.transAxes, va="top",
                fontsize=7.5, color=MUTED)
    else:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.6, 4.6), sharex=True)
    for ax, mask, color, lab in (() if args.overlay else
                                 ((ax1, hit, S1, "On the site (TP)"), (ax2, ~hit, S2, "Off the site (FP)"))):
        x = v[mask]
        n, edges = np.histogram(x, bins)
        ax.bar(edges[:-1], n, width=np.diff(edges), align="edge", color=color, linewidth=0.8,
               edgecolor=SURFACE)
        med = np.median(x)
        ax.axvline(med, color=INK, lw=1.2, ls="--")
        ax.annotate(f"median {med:.0f}" if args.metric != "probe_pae" else f"median {med:.1f}",
                    (med, ax.get_ylim()[1]), xytext=(4, -4), textcoords="offset points",
                    va="top", fontsize=7.5, color=INK2)
        ax.set_title(f"{'A' if mask is hit else 'B'}   {lab}   n = {len(x):,}", loc="left", pad=6)
        ax.set_ylabel("Copies")
        ax.set_axisbelow(True)
        ax.grid(axis="x", visible=False)
        rows.append(pd.DataFrame({"class": lab, "bin_lo": edges[:-1], "bin_hi": edges[1:], "n": n}))

    if not args.overlay:
        ax2.set_xlabel(xlab)
    what = (args.probe.capitalize() if args.probe else "all probes")
    conc = f", {args.conc} cop{'y' if args.conc == 1 else 'ies'} per prediction" if args.conc else ""
    fig.suptitle(f"Probe {mname} of copies that hit vs miss the site — {what}{conc}",
                 x=0.01, ha="left", fontsize=10.5, y=1.0)
    note = (f"On the site: a probe heavy atom ≤ {args.cut:g} Å from a crystal-ligand heavy atom. "
            f"Boltz sample 0, apo + holo pooled.\nThe two distributions overlap heavily — that overlap "
            f"is what the AUC measures (AUC = {a:.2f} here).")
    fig.text(0.5, -0.02, note, ha="center", va="top", fontsize=7.5, color=MUTED, linespacing=1.5)
    if not args.overlay:
        fig.subplots_adjust(hspace=0.32)

    suf = (f"_x{args.conc}" if args.conc else "") + (f"_{args.probe}" if args.probe else "")
    suf += "_overlay" if args.overlay else ""
    suf += "_common" if args.subset == "common" else ""
    od = ROOT / args.out_dir
    od.mkdir(parents=True, exist_ok=True)
    out = od / f"fig_{args.metric}_hist{suf}"
    pd.concat(rows, ignore_index=True).to_csv(f"{out}.csv", index=False, float_format="%.2f")
    fig.savefig(f"{out}.png")
    print(f"{len(c):,} copias | TP {int(hit.sum()):,} | FP {int((~hit).sum()):,} | AUC {a:.3f}")
    print(f"-> {out.relative_to(ROOT)}.png")


if __name__ == "__main__":
    main()

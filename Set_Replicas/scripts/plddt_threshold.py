#!/usr/bin/env python3
"""Figura: cuanto se le puede creer a la ubicacion de una copia de sonda segun su pLDDT.

El pLDDT de la sonda (probe_plddt, promedio de sus atomos pesados) es, junto con probe_pae,
la unica metrica de Boltz que cambia copia por copia: las globales (confidence_score, iptm,
complex_iplddt...) valen lo mismo para todas las copias de una prediccion.

  A  al filtrar por pLDDT >= umbral: que fraccion de las copias queda y que fraccion de esas
     cae sobre el ligando del cristal (<= 2.5 A), con la tasa sin filtrar como referencia
  B  la misma precision separada por numero de copias (1 / 3 / 5)

Mismo QC que sweep_hits.py, muestra 0 de Boltz, apo y holo juntos.

  python scripts/plddt_threshold.py [--cut 2.5] [--metric probe_plddt|probe_pae]

Salidas (results_paper/): fig_plddt_threshold.png y fig_plddt_threshold.csv
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from silc_boltz.config import load_config  # noqa: E402

# orden de sondas del paper (el de probe_order() en summary_tables)
PROBE_ORDER = ["acetate", "acetamide", "acetonitrile", "phenol",
               "isopropanol", "ethanol", "benzene", "methylammonium"]

# Paleta de referencia (skill dataviz), modo claro.
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
S1, S2 = "#2a78d6", "#eb6834"                      # slots categoricos 1 y 2 (panel A)
CONC_RAMP = {1: "#86b6ef", 3: "#2a78d6", 5: "#184f95"}   # rampa ordinal azul (panel B por copias)
# mismos colores de sonda que fig_copies_curve y las figuras de ChimeraX
PROBE_COLORS = {"acetate": "#2a78d6", "acetamide": "#eb6834", "acetonitrile": "#1baf7a",
                "phenol": "#eda100", "isopropanol": "#e87ba4", "ethanol": "#008300",
                "benzene": "#6250d6", "methylammonium": "#e34948"}

# metrica -> (rotulo del eje, nombre corto, True si mayor = mas confianza)
METRICS = {
    "probe_plddt": ("Probe pLDDT threshold", "pLDDT", True),
    "probe_pae": ("Probe interface PAE threshold (Å)", "PAE", False),
    "iptm_chain": ("Probe chain ipTM threshold", "chain ipTM", True),
}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 9, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 9.5,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def copies(cut, subset="all"):
    """Una fila por copia de sonda (muestra 0) que pasa el QC, con su pLDDT y si acierta."""
    out = []
    for s in ("apo", "holo"):
        cfg = load_config(ROOT / "config" / f"{s}.yaml")
        res, qc = Path(cfg["results_dir"]), cfg["qc"]
        r = pd.read_csv(res / "probe_runs.csv")
        sites = pd.read_csv(res / "reference_sites.csv")
        good = set(sites.loc[sites.lig_match.isin(qc["lig_match_ok"]), "case_id"])
        r = r[r.status.eq("ok") & r.case_id.isin(good) & (r.align_rmsd <= qc["max_align_rmsd"])
              & (r.seq_identity >= qc["min_seq_identity"]) & (r.model == 0)]
        c = pd.read_csv(res / "probe_copies.csv").merge(r[["run", "model", "conc", "probe", "case_id"]],
                                                        on=["run", "model"])
        ich = res / "probe_chain_iptm.csv"           # ipTM por copia (scripts/probe_chain_iptm.py)
        if ich.exists():
            c = c.merge(pd.read_csv(ich), on=["run", "model", "probe_chain"], how="left")
        out.append(c.assign(set=s))
    c = pd.concat(out, ignore_index=True)
    c["hit"] = c.min_dist <= cut
    if subset == "common":
        # mismos pares caso-sonda de la Tabla 1: los corridos con 1, 3 y 5 copias
        f = ROOT / "results_paper" / "summary" / "common_pairs_cases.csv"
        if not f.exists():
            sys.exit(f"falta {f}; corre antes: python scripts/common_pairs_list.py")
        keep = set(map(tuple, pd.read_csv(f)[["set", "case_id", "probe"]].values))
        c = c[[k in keep for k in zip(c.set, c.case_id, c.probe)]]
    return c


def curve(c, metric, grid):
    """Para cada umbral: copias que quedan, % del total y % de esas que acierta."""
    rows = []
    for t in grid:
        g = c[c[metric] >= t] if METRICS[metric][2] else c[c[metric] <= t]
        rows.append(dict(threshold=t, n=len(g), coverage=100 * len(g) / len(c),
                         precision=100 * g.hit.mean() if len(g) else np.nan))
    return pd.DataFrame(rows)


def facet(c, args, grid, xlab, mname, higher, suf):
    """Un panel chico por sonda: precision y cobertura, con la base de esa sonda."""
    probes = [p for p in PROBE_ORDER if p in set(c.probe)]
    ncol = 4
    nrow = int(np.ceil(len(probes) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.3 * ncol, 2.3 * nrow), sharex=True, sharey=True,
                             squeeze=False)
    rows = []
    for ax, probe in zip(axes.ravel(), probes):
        g = c[c.probe == probe]
        d = curve(g, args.metric, grid)
        d = d[d.n >= args.min_n]
        base = 100 * g.hit.mean()
        ax.axhline(base, ls=":", lw=1.1, color=MUTED)
        ax.plot(d.threshold, d.precision, lw=1.8, color=S1)
        ax.plot(d.threshold, d.coverage, lw=1.8, color=S2)
        ax.set_title(f"{probe.capitalize()}", loc="left", fontsize=9, pad=4)
        ax.text(0.97, 0.97, f"n = {len(g):,}\nbase {base:.0f} %", transform=ax.transAxes,
                ha="right", va="top", fontsize=7, color=MUTED, linespacing=1.4)
        ax.set_ylim(0, 100)
        ax.set_axisbelow(True)
        ax.grid(axis="x", visible=False)
        rows.append(d.assign(probe=probe))
    for ax in axes.ravel()[len(probes):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel(xlab, fontsize=8.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("% of copies", fontsize=8.5)
    h = [Line2D([], [], lw=2, color=S1, label="Copies on the site (%)"),
         Line2D([], [], lw=2, color=S2, label="Copies kept (% of all)"),
         Line2D([], [], ls=":", lw=1.1, color=MUTED, label="No filter")]
    axes[0][0].legend(handles=h, loc="lower left", bbox_to_anchor=(0, 1.22), ncol=3, fontsize=8,
                      labelcolor=INK2, handlelength=1.6)
    note = (f"Each point: keep only probe copies with {mname} {'≥' if higher else '≤'} the threshold. "
            f"On the site: a probe heavy atom ≤ {args.cut:g} Å from a crystal-ligand heavy atom.\n"
            f"Boltz sample 0, apo + holo pooled"
            + (f", {args.conc} cop{'y' if args.conc == 1 else 'ies'} per prediction" if args.conc else "")
            + f"; {len(c):,} copies over {c.case_id.nunique()} cases. The dotted line is each probe's "
            f"unfiltered rate.")
    fig.text(0.5, 0.02, note, ha="center", va="top", fontsize=7.5, color=MUTED, linespacing=1.5)
    fig.subplots_adjust(wspace=0.12, hspace=0.42)
    out = ROOT / "results_paper" / f"fig_{args.metric}_threshold{suf}_facet"
    pd.concat(rows, ignore_index=True).to_csv(f"{out}.csv", index=False, float_format="%.2f")
    fig.savefig(f"{out}.png")
    print(f"-> {out.relative_to(ROOT)}.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cut", type=float, default=2.5, help="acierto: distancia sonda-ligando (A)")
    ap.add_argument("--metric", default="probe_plddt", choices=list(METRICS))
    ap.add_argument("--min-n", type=int, default=50, help="no dibujar umbrales con menos copias")
    ap.add_argument("--probes", nargs="+", default=None, help="limitar a estas sondas")
    ap.add_argument("--facet", action="store_true", help="un panel chico por sonda")
    ap.add_argument("--split", default="conc", choices=["conc", "probe"],
                    help="que separa el panel B: numero de copias (def.) o sonda")
    ap.add_argument("--conc", type=int, default=None, choices=[1, 3, 5],
                    help="una sola concentracion (entonces la figura queda de un solo panel)")
    ap.add_argument("--subset", default="all", choices=["all", "common"],
                    help="common: solo los pares caso-sonda corridos con 1, 3 y 5 copias (como la Tabla 1)")
    args = ap.parse_args()

    c = copies(args.cut, args.subset).dropna(subset=[args.metric])
    if args.conc:
        c = c[c.conc == args.conc]
    if args.probes:
        c = c[c.probe.isin(args.probes)]
    # el panel B existe si hay mas de un grupo que mostrar
    groups = sorted(c[args.split].unique())
    one = len(groups) < 2
    base = 100 * c.hit.mean()
    lo, hi = np.percentile(c[args.metric], [1, 99.5])
    grid = np.linspace(lo, hi, 60)
    all_c = curve(c, args.metric, grid)
    all_c = all_c[all_c.n >= args.min_n]
    print(f"{len(c):,} copias, {c.case_id.nunique()} casos; tasa sin filtrar {base:.1f} %")

    fig, axes = plt.subplots(1, 1 if one else 2, figsize=(4.2 if one else 7.6, 3.5), squeeze=False)
    ax1 = axes[0][0]
    ax2 = None if one else axes[0][1]
    xlab, mname, higher = METRICS[args.metric]
    if args.facet:
        facet(c, args, grid, xlab, mname, higher,
              ("_common" if args.subset == "common" else "") + (f"_x{args.conc}" if args.conc else ""))
        return

    # --- A: cobertura y precision
    ax1.plot(all_c.threshold, all_c.precision, lw=2, color=S1, label="Copies on the site (%)")
    ax1.plot(all_c.threshold, all_c.coverage, lw=2, color=S2, label="Copies kept (% of all)")
    ax1.axhline(base, ls=":", lw=1.2, color=MUTED)
    ax1.annotate(f"no filter: {base:.0f} %", (all_c.threshold.iloc[-1], base), xytext=(-2, -4),
                 textcoords="offset points", ha="right", va="top", fontsize=7.5, color=MUTED)
    ax1.set_title((f"What a probe {mname} filter buys" if one else f"A   What a probe {mname} filter buys")
                  + (f"  ({args.conc} cop{'y' if args.conc == 1 else 'ies'})" if args.conc else "")
,
                  loc="left", pad=8)
    ax1.set_xlabel(xlab)
    ax1.set_ylabel("% of copies")
    ax1.set_ylim(0, 100)
    ax1.legend(loc="upper center", fontsize=8, labelcolor=INK2, handlelength=1.6)

    # --- B: precision por numero de copias (solo si hay mas de una)
    for key, g in (() if one else c.groupby(args.split)):
        if args.split == "conc":
            color, lab = CONC_RAMP.get(key), f"{key} cop{'y' if key == 1 else 'ies'}"
        else:
            color, lab = PROBE_COLORS.get(key, "#777777"), str(key).capitalize()
        if color is None:
            continue
        d = curve(g, args.metric, grid)
        d = d[d.n >= args.min_n]
        ax2.plot(d.threshold, d.precision, lw=2, color=color, label=lab)
        all_c = pd.concat([all_c, d.assign(**{args.split: key})], ignore_index=True)
    if one:
        ax2 = None
    else:
        ax2.axhline(base, ls=":", lw=1.2, color=MUTED)
    _ = ax2 is None or ax2.set_title("B   Same, split by "
              + ("probe" if args.split == "probe" else "number of copies")
              + ("  (common pairs)" if args.subset == "common" else ""), loc="left", pad=8)
    if ax2 is not None:
        ax2.set_xlabel(xlab)
        ax2.set_ylabel("Copies on the site (%)")
        ax2.set_ylim(0, 100)
        ax2.legend(loc="upper left", fontsize=8, labelcolor=INK2, handlelength=1.6)

    for ax in [a for a in (ax1, ax2) if a is not None]:
        ax.set_axisbelow(True)
        ax.grid(axis="x", visible=False)

    note = (f"Each point: keep only probe copies with {mname} {'≥' if higher else '≤'}"
            f" the threshold. On the site: a probe heavy atom ≤ {args.cut:g} Å from a crystal-ligand heavy "
            f"atom.\nBoltz sample 0, apo + holo pooled"
            + (", " + " and ".join(p.capitalize() for p in args.probes) + " only" if args.probes else "")
            + (f", {args.conc} cop{'y' if args.conc == 1 else 'ies'} per prediction" if args.conc else "")
            + f", {len(c):,} copies over {c.case_id.nunique()} cases;\n"
            + f"thresholds keeping fewer than {args.min_n} copies are not drawn."
            + ("\nOnly case–probe pairs run with 1, 3 and 5 copies (same pairs in every curve)."
               if args.subset == "common" else ""))
    fig.text(0.5, -0.04, note, ha="center", va="top", fontsize=7.5, color=MUTED, linespacing=1.5)
    fig.subplots_adjust(wspace=0.28)

    suf = (("_common" if args.subset == "common" else "") + (f"_x{args.conc}" if args.conc else "")
           + ("_byprobe" if args.split == "probe" else "")
           + ("_" + "-".join(args.probes) if args.probes else ""))
    out = ROOT / "results_paper" / f"fig_{args.metric}_threshold{suf}"
    all_c.to_csv(f"{out}.csv", index=False, float_format="%.2f")
    fig.savefig(f"{out}.png")
    print(f"-> {out.relative_to(ROOT)}.png")


if __name__ == "__main__":
    main()

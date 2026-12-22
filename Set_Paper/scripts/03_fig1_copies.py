#!/usr/bin/env python3
"""Figura 1 del paper rehecha con la clasificacion nueva (Dic).

Deteccion del sitio segun el numero de copias de sonda (1, 3, 5), una linea por sonda,
sobre el SET COMUN: pares caso-sonda con prediccion que pasa el QC en x1, x3 y x5.
Apo + holo agrupados (aciertos / predicciones sumados), Boltz sample 0,
acierto = al menos una copia con un atomo pesado a <= 2.5 A del ligando del cristal.

Mismo criterio que Set_Replicas/scripts/copies_curve.py (fuente de la Figura 1 publicada);
lo unico que cambia es la clasificacion. Se excluyen discardable y unclassified.

  python scripts/03_fig1_copies.py            # clasificacion nueva
  python scripts/03_fig1_copies.py --old      # control: reproduce la figura publicada

Salidas (Set_Paper/results_paper/): fig1_copies_curve.png y .csv
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
REPL = PAPER.parent / "Set_Replicas"
sys.path.insert(0, str(REPL / "src"))
from silc_boltz.config import load_config  # noqa: E402

NEW_CLS = PAPER / "clasification" / "resumen_sistemas_clasificacion_Dic.csv"
OLD_CLS = REPL / "clasification" / "resumen_sistemas_clasificacion(2).csv"
POCKETS = ["rigid", "flexible", "cryptic"]
CONCS = [1, 3, 5]
CUT = 2.5
OUT = PAPER / "results_paper"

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


def qc_runs(s):
    cfg = load_config(str(REPL / "config" / f"{s}.yaml"))
    res = Path(cfg["results_dir"])
    runs = pd.read_csv(res / "probe_runs.csv")
    sites = pd.read_csv(res / "reference_sites.csv")
    qc = cfg["qc"]
    good = set(sites.loc[sites.lig_match.isin(qc["lig_match_ok"]), "case_id"])
    runs = runs[runs.status.eq("ok") & runs.case_id.isin(good) & (runs.align_rmsd <= qc["max_align_rmsd"])
                & (runs.seq_identity >= qc["min_seq_identity"]) & (runs.model == 0)
                & runs.conc.isin(CONCS)].copy()
    runs["hit"] = runs.best_min_dist <= CUT
    return runs.assign(set=s)


def common(runs, cls):
    """Pares caso-sonda con QC ok en 1, 3 y 5 copias, de las clases consideradas."""
    d = runs.merge(cls, on="case_id")
    d = d[d.pocket.isin(POCKETS)]
    keep = d.groupby(["set", "case_id", "probe"]).conc.apply(lambda s: set(CONCS) <= set(s))
    keep = set(keep[keep].index)
    return d[[k in keep for k in zip(d.set, d.case_id, d.probe)]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", action="store_true", help="control: clasificacion vieja")
    args = ap.parse_args()

    cls = (pd.read_csv(OLD_CLS if args.old else NEW_CLS, usecols=["system", "classification"])
           .rename(columns={"system": "case_id", "classification": "pocket"}))
    d = common(pd.concat([qc_runs(s) for s in ("apo", "holo")]), cls)

    g = d.groupby(["probe", "conc"]).hit.agg(["sum", "size"])
    pct = (100 * g["sum"] / g["size"]).unstack("conc")[CONCS]
    n = g["size"].unstack("conc")[CONCS]
    order = pct[CONCS[-1]].sort_values(ascending=False).index.tolist()
    pct, n = pct.reindex(order), n.reindex(order)
    pct.loc["all"] = [100 * d[d.conc == c].hit.mean() for c in CONCS]
    n.loc["all"] = [len(d[d.conc == c]) for c in CONCS]

    print(("CLASIFICACION VIEJA (control)" if args.old else "CLASIFICACION NUEVA"))
    print(pct.round(1).to_string(), "\n\nn por punto:\n", n.to_string(), sep="")
    if args.old:
        return

    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    for i, probe in enumerate(pct.index):
        y = pct.loc[probe]
        is_all = probe == "all"
        ax.plot(CONCS, y, marker="o", ms=4.5, lw=2.2 if is_all else 1.6, zorder=4 if is_all else 3,
                color=INK if is_all else SERIES[i], ls="--" if is_all else "-",
                label="All probes" if is_all else probe.capitalize(),
                markeredgecolor=SURFACE, markeredgewidth=0.8)

    ax.set_xlabel("Probe copies in the prediction")
    ax.set_ylabel("Predictions with ≥ 1 copy on the site (%)")
    ax.set_xticks(CONCS)
    ax.set_xlim(CONCS[0] - 0.3, CONCS[-1] + 0.3)
    ax.set_ylim(5 * np.floor(pct.min().min() / 5) - 2, 5 * np.ceil(pct.max().max() / 5) + 2)
    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)
    h, lab = ax.get_legend_handles_labels()
    o = sorted(range(len(lab)), key=lambda i: -pct.iloc[i, -1])
    ax.legend([h[i] for i in o], [lab[i] for i in o], loc="center left", bbox_to_anchor=(1.02, 0.5),
              fontsize=8, labelcolor=INK2, handlelength=1.6)
    ax.set_title("Site detection vs number of probe copies", pad=10)
    npt = int(n.loc["all"].iloc[0])
    lo, hi = int(n.drop(index="all").iloc[:, 0].min()), int(n.drop(index="all").iloc[:, 0].max())
    fig.text(0.5, -0.04, "Hit: ≥ 1 probe copy with a heavy atom ≤ 2.5 Å from a crystal-ligand heavy atom. "
             f"Boltz sample 0, apo + holo pooled;\ncase–probe pairs common to all copy numbers "
             f"({npt:,} predictions per point, {lo}–{hi} per probe).",
             ha="center", va="top", fontsize=7.5, color=MUTED, linespacing=1.5)

    OUT.mkdir(exist_ok=True)
    pct.join(n, rsuffix="_n").to_csv(OUT / "fig1_copies_curve.csv", float_format="%.1f")
    fig.savefig(OUT / "fig1_copies_curve.png")
    print(f"\n{OUT}/fig1_copies_curve.png")


if __name__ == "__main__":
    main()

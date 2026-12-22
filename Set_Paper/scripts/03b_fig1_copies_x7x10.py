#!/usr/bin/env python3
"""Figura 1 extendida a 7 y 10 copias (clasificacion Dic).

Igual que 03_fig1_copies.py (QC, Boltz sample 0, acierto = al menos una copia con un atomo
pesado a <= 2.5 A del ligando del cristal, apo + holo agrupados, solo rigid/flexible/cryptic),
pero con x1, x3, x5, x7 y x10. x1-x5 salen de config/{apo,holo}.yaml y x7/x10 de
config/{apo,holo}_x7x10.yaml (Set_Replicas).

Set comun: pares caso-sonda con prediccion que pasa el QC en TODAS las copias (1, 3, 5, 7, 10).
Es el set comun de la Figura 1 (x1/x3/x5) menos los pares que no tienen x7 o x10.

  python scripts/03b_fig1_copies_x7x10.py

Salidas (Set_Paper/results_paper/): fig1_copies_curve_x7x10.png y .csv
"""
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

CLS = PAPER / "clasification" / "resumen_sistemas_clasificacion_Dic.csv"
POCKETS = ["rigid", "flexible", "cryptic"]
CONCS = [1, 3, 5, 7, 10]
CUT = 2.5
OUT = PAPER / "results_paper"
# (set, config): x1-x5 y x7/x10 vienen de configs distintas
CONFIGS = [("apo", "apo"), ("holo", "holo"), ("apo", "apo_x7x10"), ("holo", "holo_x7x10")]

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


def qc_runs(s, cfg_name):
    cfg = load_config(str(REPL / "config" / f"{cfg_name}.yaml"))
    res = Path(cfg["results_dir"])
    runs = pd.read_csv(res / "probe_runs.csv")
    sites = pd.read_csv(res / "reference_sites.csv")
    qc = cfg["qc"]
    good = set(sites.loc[sites.lig_match.isin(qc["lig_match_ok"]), "case_id"])
    runs = runs[runs.status.eq("ok") & runs.case_id.isin(good) & (runs.align_rmsd <= qc["max_align_rmsd"])
                & (runs.seq_identity >= qc["min_seq_identity"]) & (runs.model == 0)
                & runs.conc.isin(CONCS)].copy()
    runs["hit"] = runs.best_min_dist <= CUT
    return runs[["case_id", "probe", "conc", "hit", "best_min_dist", "run"]].assign(set=s)


def main():
    cls = (pd.read_csv(CLS, usecols=["system", "classification"])
           .rename(columns={"system": "case_id", "classification": "pocket"}))
    d = pd.concat([qc_runs(s, c) for s, c in CONFIGS]).merge(cls, on="case_id")
    d = d[d.pocket.isin(POCKETS)]
    d = d.drop_duplicates(["set", "case_id", "probe", "conc"])

    have = d.groupby(["set", "case_id", "probe"]).conc.apply(set)
    base = have[have.apply(lambda s: {1, 3, 5} <= s)]               # set comun de la Figura 1
    full = base[base.apply(lambda s: set(CONCS) <= s)]
    print(f"pares comunes x1/x3/x5: {len(base)}  |  con x7 y x10 tambien: {len(full)}")
    lost = base.index.difference(full.index).to_frame(index=False)
    lost["falta"] = [", ".join(f"x{c}" for c in CONCS if c not in base[k]) for k in base.index.difference(full.index)]
    print("pares que se pierden:\n" + lost.to_string(index=False))

    keep = set(full.index)
    d = d[[k in keep for k in zip(d.set, d.case_id, d.probe)]]
    g = d.groupby(["probe", "conc"]).hit.agg(["sum", "size"])
    pct = (100 * g["sum"] / g["size"]).unstack("conc")[CONCS]
    n = g["size"].unstack("conc")[CONCS]
    order = pct[CONCS[-1]].sort_values(ascending=False).index.tolist()
    pct, n = pct.reindex(order), n.reindex(order)
    pct.loc["all"] = [100 * d[d.conc == c].hit.mean() for c in CONCS]
    n.loc["all"] = [len(d[d.conc == c]) for c in CONCS]
    print(pct.round(1).to_string(), "\n\nn por punto:\n", n.to_string(), sep="")

    # color fijo por sonda: el mismo que en la Figura 1 (orden por % en x5)
    fig1 = pct.drop(index="all")[5].sort_values(ascending=False).index.tolist()
    color = {p: SERIES[i] for i, p in enumerate(fig1)}

    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    for probe in pct.index:
        is_all = probe == "all"
        ax.plot(CONCS, pct.loc[probe], marker="o", ms=4.5, lw=2.2 if is_all else 1.6, zorder=4 if is_all else 3,
                color=INK if is_all else color[probe], ls="--" if is_all else "-",
                label="All probes" if is_all else probe.capitalize(),
                markeredgecolor=SURFACE, markeredgewidth=0.8)

    ax.set_xlabel("Probe copies in the prediction")
    ax.set_ylabel("Predictions with ≥ 1 copy on the site (%)")
    ax.set_xticks(CONCS)
    ax.set_xlim(CONCS[0] - 0.5, CONCS[-1] + 0.5)
    ax.set_ylim(5 * np.floor(pct.min().min() / 5) - 2, min(100, 5 * np.ceil(pct.max().max() / 5) + 2))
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
    pct.join(n, rsuffix="_n").to_csv(OUT / "fig1_copies_curve_x7x10.csv", float_format="%.1f")
    fig.savefig(OUT / "fig1_copies_curve_x7x10.png")
    print(f"\n{OUT}/fig1_copies_curve_x7x10.png")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Runs N' Poses: acierto segun la similitud con el entrenamiento de Boltz-2, como figura.

Figura 4 del cuerpo y Table S11 del SI enviado (era Table 6 del cuerpo). Dos cambios pedidos:
  - se elimina el bin sim90_100 (solo 41 casos / 324 predicciones, el mas ruidoso de los cinco);
  - pasa de tabla a figura, con el estilo de la Figura S3.

La clasificacion de bolsillos (rigid/flexible/cryptic) NO interviene aca: los grupos son de
similitud con el entrenamiento, asi que la reclasificacion de Diciembre no afecta estos numeros.
Lo unico que cambia respecto de lo publicado es quitar un bin y el formato.

Criterio, igual que Set_Replicas/scripts/summary_rnp.py -> t03_hit_rate_by_probe:
QC de config/rnp.yaml, corte 2.5 A, muestra 0 de Boltz, 1 copia, secuencia holo del cristal.

  python scripts/09_rnp_similarity.py            # figura sin el bin >90
  python scripts/09_rnp_similarity.py --old      # control: reproduce la tabla publicada (5 bins)
  python scripts/09_rnp_similarity.py --keep-90  # la figura con los 5 bins, para comparar

Salidas (Set_Paper/results_paper/):
  figS_rnp_similarity.png, figS_rnp_similarity.csv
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

PAPER = Path(__file__).resolve().parents[1]
REPL = PAPER.parent / "Set_Replicas"
RES = REPL / "results_rnp"
CLS = REPL / "config" / "rnp_similarity_classes.csv"

# de menos a mas parecido al entrenamiento; 'train' es el caso limite de similitud maxima
GROUPS = ["sim00_40", "sim40_70", "sim70_90", "sim90_100", "train"]
GLAB = {"sim00_40": "< 40", "sim40_70": "40–70", "sim70_90": "70–90",
        "sim90_100": "> 90", "train": "In training"}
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


def load():
    qc = yaml.safe_load(open(REPL / "config" / "rnp.yaml"))["qc"]
    r = pd.read_csv(RES / "probe_runs.csv", low_memory=False)
    st = pd.read_csv(RES / "reference_sites.csv")
    good = set(st.loc[st.lig_match.isin(qc["lig_match_ok"]), "case_id"])
    r = r[r.status.eq("ok") & r.case_id.isin(good) & (r.align_rmsd <= qc["max_align_rmsd"])
          & (r.seq_identity >= qc["min_seq_identity"]) & (r.model == 0)].copy()
    cls = (pd.read_csv(CLS, usecols=["system", "classification"])
           .rename(columns={"system": "case_id", "classification": "group"}))
    r = r.merge(cls, on="case_id")
    r = r[r.group.isin(GROUPS)]
    r["hit"] = r.best_min_dist <= CUT
    return r


def table(r, groups):
    g = r[r.group.isin(groups)]
    pct = g.pivot_table(index="probe", columns="group", values="hit", aggfunc="mean") * 100
    n = g.pivot_table(index="probe", columns="group", values="hit", aggfunc="size")
    pct, n = pct[groups], n[groups]
    pct.loc["all"] = [100 * g[g.group == x].hit.mean() for x in groups]
    n.loc["all"] = [int((g.group == x).sum()) for x in groups]
    order = pct.drop(index="all").mean(axis=1).sort_values(ascending=False).index.tolist()
    return pct.reindex(order + ["all"]), n.reindex(order + ["all"]), g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", action="store_true", help="control: reproduce la tabla publicada")
    ap.add_argument("--keep-90", action="store_true", help="conservar el bin > 90")
    args = ap.parse_args()

    r = load()
    groups = GROUPS if (args.old or args.keep_90) else [g for g in GROUPS if g != "sim90_100"]
    pct, n, g = table(r, groups)

    print("CONTROL: tabla publicada (5 bins)" if args.old
          else f"FIGURA ({len(groups)} bins)" + ("" if args.keep_90 else ", sin el bin > 90"))
    show = pct.round(1).rename(columns=GLAB)
    show.insert(len(show.columns), "n", n.sum(axis=1).astype(int))
    print(show.to_string())
    ncase = g.groupby("group").case_id.nunique()
    print("\ncasos por grupo: " + ", ".join(f"{GLAB[x]} {ncase[x]}" for x in groups)
          + f"  (total {g.case_id.nunique()})")
    if args.old:
        return

    OUT.mkdir(exist_ok=True)
    pct.join(n, rsuffix="_n").to_csv(OUT / "figS_rnp_similarity.csv", float_format="%.1f")

    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    for i, probe in enumerate(pct.index):
        is_all = probe == "all"
        ax.plot(x, pct.loc[probe], marker="o", ms=4.5, lw=2.2 if is_all else 1.6,
                zorder=4 if is_all else 3, color=INK if is_all else SERIES[i],
                ls="--" if is_all else "-", label="All probes" if is_all else probe.capitalize(),
                markeredgecolor=SURFACE, markeredgewidth=0.8)
    ax.set_xlabel("Similarity to the Boltz-2 training set")
    ax.set_ylabel("Predictions with a probe on the site (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([GLAB[v] for v in groups])
    ax.set_xlim(-0.3, len(groups) - 0.7)
    ax.set_ylim(5 * np.floor(pct.min().min() / 5) - 2, 5 * np.ceil(pct.max().max() / 5) + 2)
    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)
    h, lab = ax.get_legend_handles_labels()
    o = sorted(range(len(lab)), key=lambda i: -pct.iloc[i].mean())
    ax.legend([h[i] for i in o], [lab[i] for i in o], loc="center left", bbox_to_anchor=(1.02, 0.5),
              fontsize=8, labelcolor=INK2, handlelength=1.6)
    ax.set_title("Probe placement vs similarity to the training set", pad=10)
    fig.text(0.5, -0.04,
             "Runs N' Poses benchmark. Hit: probe heavy atom ≤ 2.5 Å from a crystal-ligand heavy atom "
             "(Cα superposition).\nThe first bins are post-cutoff complexes (released after 1 June 2023) "
             "binned by similarity to the closest\npre-cutoff PDB entry; In training are earlier complexes, "
             "the limiting case of maximum similarity.\nOne probe copy; Boltz-2 sample 0. Cases per bin: "
             + ", ".join(f"{GLAB[v]} {ncase[v]}" for v in groups) + ".",
             ha="center", va="top", fontsize=7.5, color=MUTED, linespacing=1.5)
    fig.savefig(OUT / "figS_rnp_similarity.png")
    plt.close(fig)
    print(f"\n{OUT}/figS_rnp_similarity.png")


if __name__ == "__main__":
    main()

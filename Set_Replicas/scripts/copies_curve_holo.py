#!/usr/bin/env python3
"""Figura: deteccion del sitio segun el numero de copias de sonda (1, 3, 5, 7, 10), una linea por sonda.

Solo HOLO: junta x1/x3/x5 de config/holo.yaml (results_holo) con x7/x10 de config/holo_common.yaml
(results_holo_common). Mismo QC y criterio que sweep_hits.py: Boltz sample 0, acierto = al menos
1 copia con un atomo pesado a <= --cutoff A del ligando del cristal, solo bolsillos clasificados.

Dos paneles: todas las predicciones, y solo pares caso-sonda presentes en todas las concentraciones.

  python scripts/copies_curve_holo.py
  python scripts/copies_curve_holo.py --cutoff 3

Salidas (results_holo_common/): fig_copies_curve_holo.png y fig_copies_curve_holo.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from silc_boltz.config import load_config  # noqa: E402
from copies_curve import INK, INK2, MUTED, SERIES, SURFACE, plt  # noqa: E402  (estilo compartido)

CONFIGS = ["config/holo.yaml", "config/holo_common.yaml"]


def load_runs(cfg_path, cut):
    """Predicciones model_0 que pasan el QC (igual que sweep_hits.py)."""
    cfg = load_config(str(ROOT / cfg_path))
    res = cfg["results_dir"]
    runs = pd.read_csv(res / "probe_runs.csv")
    sites = pd.read_csv(res / "reference_sites.csv")
    qc = cfg["qc"]
    good = set(sites.loc[sites.lig_match.isin(qc["lig_match_ok"]), "case_id"])
    runs = runs[runs.status.eq("ok") & runs.case_id.isin(good) & (runs.align_rmsd <= qc["max_align_rmsd"])
                & (runs.seq_identity >= qc["min_seq_identity"]) & (runs.model == 0)].copy()
    cls = pd.read_csv(cfg["pocket_classification"], usecols=["system", "classification"])
    runs = runs.merge(cls.rename(columns={"system": "case_id", "classification": "pocket"}), on="case_id")
    runs = runs[runs.pocket.isin(cfg["pocket_classes"])]
    runs["hit"] = runs.best_min_dist <= cut
    return runs[["case_id", "probe", "conc", "pocket", "hit"]]


def rates(d):
    d = pd.concat([d, d.assign(probe="all")])
    g = d.groupby(["probe", "conc"]).hit.agg(n="size", n_hit="sum")
    return (100 * g.n_hit / g.n).unstack("conc"), g.n.unstack("conc")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cutoff", type=float, default=2.5)
    args = ap.parse_args()

    runs = pd.concat([load_runs(c, args.cutoff) for c in CONFIGS], ignore_index=True)
    concs = sorted(runs.conc.unique())
    common = set.intersection(*[set(zip(g.case_id, g.probe)) for _, g in runs.groupby("conc")])
    panels = {"all": runs, "common": runs[[k in common for k in zip(runs.case_id, runs.probe)]]}
    print(f"concentraciones: {concs}  |  pares caso-sonda comunes a todas: {len(common)}")

    res = {k: rates(d) for k, d in panels.items()}
    order = res["all"][0].drop(index="all").mean(axis=1).sort_values(ascending=False).index.tolist() + ["all"]
    color = {p: SERIES[i] for i, p in enumerate(order[:-1])}

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
    titles = {"all": "All predictions", "common": f"Case–probe pairs common to all ({len(common)} pairs)"}
    tables = []
    for ax, (k, (pct, n)) in zip(axes, res.items()):
        pct, n = pct.reindex(order), n.reindex(order)
        for probe in order:
            is_all = probe == "all"
            ax.plot(concs, pct.loc[probe, concs], marker="o", ms=4.5, lw=2.2 if is_all else 1.6,
                    zorder=4 if is_all else 3, color=INK if is_all else color[probe], ls="--" if is_all else "-",
                    label="All probes" if is_all else probe.capitalize(),
                    markeredgecolor=SURFACE, markeredgewidth=0.8)
        ax.set_title(titles[k], pad=8)
        ax.set_xlabel("Probe copies in the prediction")
        ax.set_xticks(concs)
        ax.set_axisbelow(True)
        ax.grid(axis="x", visible=False)
        nn = n.loc["all"]
        ax.text(0.02, 0.02, "n = " + ", ".join(f"{int(nn[c])}" for c in concs) + " (all probes, per point)",
                transform=ax.transAxes, fontsize=7, color=MUTED)
        t = pct.round(1).join(n, rsuffix="_n")
        t.columns = pd.MultiIndex.from_product([[k], t.columns.astype(str)])
        tables.append(t)
        print(f"\n[{k}] % acierto\n" + pct.round(1).to_string() + f"\n[{k}] n\n" + n.to_string())

    axes[0].set_ylabel("Predictions with ≥ 1 copy on the site (%)")
    h, lab = axes[0].get_legend_handles_labels()
    last = res["all"][0].reindex(order)[concs[-1]]
    idx = sorted(range(len(lab)), key=lambda i: -last.iloc[i])
    axes[1].legend([h[i] for i in idx], [lab[i] for i in idx], loc="center left", bbox_to_anchor=(1.02, 0.5),
                   fontsize=8, labelcolor=INK2, handlelength=1.6)
    fig.suptitle("Site detection vs number of probe copies — holo sequence", color=INK, fontsize=11, y=1.02)
    fig.text(0.5, -0.04, f"Hit: ≥ 1 probe copy with a heavy atom ≤ {args.cutoff:g} Å from a crystal-ligand heavy atom. "
             "Boltz sample 0, holo sequence, classified pockets. x7 and x10 runs still in progress.",
             ha="center", va="top", fontsize=7.5, color=MUTED)

    out = ROOT / "results_holo_common" / "fig_copies_curve_holo"
    suf = "" if args.cutoff == 2.5 else f"_{args.cutoff:g}A"
    pd.concat(tables, axis=1).to_csv(f"{out}{suf}.csv")
    fig.savefig(f"{out}{suf}.png")
    print(f"\n{out.relative_to(ROOT)}{suf}.png")


if __name__ == "__main__":
    main()

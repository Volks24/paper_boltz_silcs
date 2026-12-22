#!/usr/bin/env python3
"""Tabla del paper: distribucion de la distancia minima sonda-ligando por copia (model_0).

Lee results_apo/sweep/dist_bins.csv y results_holo/sweep/dist_bins.csv (sweep_hits.py)
y arma una tabla con filas = intervalos de distancia y columnas = set (apo / holo) x
copias de sonda, todas las sondas y bolsillos juntos.

Salidas (results_paper/):
  table_probe_ligand_distance.csv / .png
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from silc_boltz.tables import draw_table  # noqa: E402

BIN_LABELS = {"<1": "< 1.0", "1-2": "1.0–2.0", "2-2.5": "2.0–2.5", "2.5-3": "2.5–3.0", "3-4": "3.0–4.0",
              "4-6": "4.0–6.0", "6-10": "6.0–10.0", ">=10": "≥ 10.0"}
SETS = [("apo", "Apo sequence"), ("holo", "Holo sequence")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pocket", default="all", help="tipo de bolsillo (rigid/flexible/cryptic/all)")
    ap.add_argument("--probe", default="all", help="sonda (o all)")
    args = ap.parse_args()
    out = ROOT / "results_paper"
    out.mkdir(exist_ok=True)

    pct, num, groups = [], [], []
    for s, label in SETS:
        d = pd.read_csv(ROOT / f"results_{s}" / "sweep" / "dist_bins.csv")
        d = d[(d.pocket == args.pocket) & (d.probe == args.probe)]
        p = d.pivot(index="dist_bin", columns="conc", values="pct").reindex(list(BIN_LABELS))
        n = d.groupby("conc").n_copies.sum()
        p.columns = n.index = [f"{s}_x{c}" for c in p.columns]
        pct.append(p)
        num.append(n)
        groups.append((label, p.shape[1]))
    pct, num = pd.concat(pct, axis=1), pd.concat(num)

    csv = pct.copy()
    csv.index = [BIN_LABELS[b] for b in csv.index]
    csv.loc["Total copies (n)"] = num
    csv.index.name = "min_dist_A"
    suffix = "" if (args.pocket, args.probe) == ("all", "all") else f"_{args.pocket}_{args.probe}"
    csv.to_csv(out / f"table_probe_ligand_distance{suffix}.csv", float_format="%.1f")

    fmt = pct.apply(lambda col: col.map("{:.1f}".format)).astype(object)
    fmt.loc["Total copies (n)"] = num.map("{:,.0f}".format)
    fmt.index = [BIN_LABELS.get(b, b) for b in fmt.index]
    fmt.index.name = "Min. distance (Å)"
    fmt.columns = [f"{c.split('_x')[1]} cop{'y' if c.endswith('_x1') else 'ies'}" for c in fmt.columns]
    scope = []
    if args.pocket != "all":
        scope.append(f"{args.pocket} pockets")
    if args.probe != "all":
        scope.append(args.probe)
    draw_table(fmt, "Probe–ligand distance per probe copy (% of copies)" + (f" — {', '.join(scope)}" if scope else ""),
               out / f"table_probe_ligand_distance{suffix}.png", bold_last_col=False, first_col_w=1.9, col_w=0.95,
               col_groups=groups,
               note="Minimum heavy-atom distance from each probe copy to the crystal ligand (Cα superposition on "
                    "the holo crystal).\nBoltz sample 0; all probes and pocket types pooled; intervals include "
                    "the lower bound.")
    print(fmt.to_string())
    print(f"-> {out}")


if __name__ == "__main__":
    main()

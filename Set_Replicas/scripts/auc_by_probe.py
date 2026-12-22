#!/usr/bin/env python3
"""Heatmap del AUC por sonda y metrica de confianza por copia.

Las tres metricas que varian copia por copia (probe pLDDT, probe interface PAE y el ipTM
proteina-sonda de pair_chains_iptm) contra el acierto de esa copia (<= cut A del ligando).
Una fila por sonda, una columna por metrica y numero de copias.

  python scripts/auc_by_probe.py                 # 1, 3 y 5 copias
  python scripts/auc_by_probe.py --concs 1       # solo 1 copia
  python scripts/auc_by_probe.py --subset common

Salidas (results_paper/parametros/): auc_by_probe[_common].png y .csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from plddt_threshold import INK, PROBE_ORDER, copies  # noqa: E402
from silc_boltz.tables import draw_table  # noqa: E402

# (columna, etiqueta, signo): -1 si menor = mas confianza
METRICS = [("probe_plddt", "pLDDT", 1), ("probe_pae", "PAE", -1), ("iptm_chain", "ipTM", 1)]
# rampa azul de referencia (dataviz), solo pasos claros para que el texto negro se lea
RAMP = ["#f4f9fe", "#dcebfc", "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec"]
LO, HI = 0.50, 0.75


def auc(score, label):
    npos = int(label.sum())
    nneg = len(label) - npos
    if not npos or not nneg:
        return np.nan
    r = rankdata(score)
    return float((r[label].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--concs", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--subset", default="all", choices=["all", "common"])
    ap.add_argument("--cut", type=float, default=2.5)
    ap.add_argument("--out-dir", default="results_paper/parametros")
    args = ap.parse_args()

    from matplotlib.colors import LinearSegmentedColormap, to_hex
    cmap = LinearSegmentedColormap.from_list("auc", RAMP)

    c = copies(args.cut, args.subset)
    rows = []
    for probe in [p for p in PROBE_ORDER if p in set(c.probe)] + ["all"]:
        g = c if probe == "all" else c[c.probe == probe]
        for conc in args.concs:
            d = g[g.conc == conc]
            for col, lab, sign in METRICS:
                ok = d[col].notna()
                rows.append(dict(probe=probe, conc=conc, metric=lab, n=int(ok.sum()),
                                 n_pos=int(d.loc[ok, "hit"].sum()),
                                 auc=auc(sign * d.loc[ok, col].to_numpy(float),
                                         d.loc[ok, "hit"].to_numpy(bool))))
    tab = pd.DataFrame(rows)

    cols = [(c_, m) for c_ in args.concs for _, m, _ in METRICS]
    v = tab.pivot(index="probe", columns=["conc", "metric"], values="auc")
    order = [p for p in PROBE_ORDER if p in v.index] + ["all"]
    v = v.loc[order, cols]
    v.index = ["All probes" if p == "all" else p.capitalize() for p in order]
    v.index.name = "Probe"
    v.columns = [m for _, m in cols]
    colors = v.map(lambda x: to_hex(cmap(np.clip((x - LO) / (HI - LO), 0, 1))))
    groups = [(f"{c_} cop{'y' if c_ == 1 else 'ies'}", len(METRICS)) for c_ in args.concs]

    od = ROOT / args.out_dir
    od.mkdir(parents=True, exist_ok=True)
    name = "auc_by_probe" + ("_common" if args.subset == "common" else "")
    sub = " · case–probe pairs common to 1, 3 and 5 copies" if args.subset == "common" else ""
    draw_table(v.map(lambda x: f"{x:.2f}").astype(object),
               f"AUC ROC by probe: per-copy Boltz confidence vs probe on the ligand (≤ {args.cut:g} Å)" + sub,
               od / f"{name}.png", col_groups=groups, bold_last_col=False,
               first_col_w=2.0, col_w=0.95, cell_colors=colors,
               note="Probe pLDDT, probe interface PAE and the protein–probe ipTM (pair_chains_iptm): the three\n"
                    "metrics that change from copy to copy; the global ones (confidence score, "
                    "ipTM,\npLDDT, PDE…) are the same for every copy of a prediction. Positive: a probe heavy "
                    "atom ≤ "
                    f"{args.cut:g} Å\nfrom a crystal-ligand heavy atom. Boltz sample 0, apo and holo pooled. "
                    f"Shading: {LO:.2f} (chance) to {HI:.2f}.")
    tab.to_csv(od / f"{name}.csv", index=False, float_format="%.4f")
    print(v.round(3).to_string())
    print(f"\n-> {(od / name).relative_to(ROOT)}.png")


if __name__ == "__main__":
    main()

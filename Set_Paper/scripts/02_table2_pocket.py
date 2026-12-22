#!/usr/bin/env python3
"""Tabla 2 del paper rehecha con la clasificacion nueva (Dic).

Hit rate por sonda y tipo de bolsillo, 1 copia de sonda, apo + holo agrupados
(aciertos / predicciones sumados, no promedio de porcentajes). Mismo criterio que
Set_Replicas/scripts/summary_tables.py:pocket_heatmaps() -> t03_by_pocket_1copy_pooled_heatmap,
que es la fuente de la Table 2 publicada; lo unico que cambia es la clasificacion.

Las mediciones y el QC salen de Set_Replicas (config/apo.yaml, config/holo.yaml).
Se excluyen discardable y unclassified.

Salidas (Set_Paper/results_paper/):
  table2_hit_rate_by_probe_and_pocket.csv  % y n por sonda x bolsillo
  table2_hit_rate_by_probe_and_pocket.png  tabla estilo paper
  table2_old_vs_new.csv                    comparacion con la clasificacion vieja
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parents[1]
REPL = PAPER.parent / "Set_Replicas"
sys.path.insert(0, str(REPL / "src"))
from silc_boltz.config import load_config  # noqa: E402
from silc_boltz.tables import draw_table  # noqa: E402

NEW_CLS = PAPER / "clasification" / "resumen_sistemas_clasificacion_Dic.csv"
OLD_CLS = REPL / "clasification" / "resumen_sistemas_clasificacion(2).csv"
POCKETS = ["rigid", "flexible", "cryptic"]
LABELS = {"rigid": "Rigid", "flexible": "Flexible", "cryptic": "Cryptic", "all": "All"}
CUT = 2.5
OUT = PAPER / "results_paper"
GREEN_PASTEL = ["#f4faf3", "#d6efd2", "#b4e0ac", "#8ecd85", "#6db865"]


def qc_runs(s):
    """Predicciones de 1 copia que pasan el QC, sample 0, sin clasificar todavia."""
    cfg = load_config(str(REPL / "config" / f"{s}.yaml"))
    res = Path(cfg["results_dir"])
    runs = pd.read_csv(res / "probe_runs.csv")
    sites = pd.read_csv(res / "reference_sites.csv")
    qc = cfg["qc"]
    good = set(sites.loc[sites.lig_match.isin(qc["lig_match_ok"]), "case_id"])
    runs = runs[runs.status.eq("ok") & runs.case_id.isin(good) & (runs.align_rmsd <= qc["max_align_rmsd"])
                & (runs.seq_identity >= qc["min_seq_identity"]) & (runs.model == 0) & (runs.conc == 1)].copy()
    runs["hit"] = runs.best_min_dist <= CUT
    return runs.assign(set=s)


def rates(runs, cls):
    """% de acierto por sonda x bolsillo, apo + holo agrupados; devuelve (pct, n, n_casos)."""
    d = runs.merge(cls, on="case_id")
    d = d[d.pocket.isin(POCKETS)]
    order = (d.groupby("probe").hit.mean().sort_values(ascending=False).index.tolist())
    rows, ns, cases = {}, {}, {}
    for p in POCKETS + ["all"]:
        g = d if p == "all" else d[d.pocket == p]
        rows[LABELS[p]] = g.groupby("probe").hit.mean().mul(100).reindex(order)
        ns[LABELS[p]] = g.groupby("probe").hit.size().reindex(order)
        rows[LABELS[p]].loc["All probes"] = 100 * g.hit.mean()
        ns[LABELS[p]].loc["All probes"] = len(g)
        cases[p] = {s: g.loc[g.set == s, "case_id"].nunique() for s in ("apo", "holo")}
    pct = pd.DataFrame(rows)
    n = pd.DataFrame(ns)
    pct.index = n.index = ["All probes" if i == "All probes" else i.capitalize() for i in pct.index]
    pct.index.name = n.index.name = "Probe"
    return pct, n, cases


def main():
    runs = pd.concat([qc_runs(s) for s in ("apo", "holo")])
    new = (pd.read_csv(NEW_CLS, usecols=["system", "classification"])
           .rename(columns={"system": "case_id", "classification": "pocket"}))
    old = (pd.read_csv(OLD_CLS, usecols=["system", "classification"])
           .rename(columns={"system": "case_id", "classification": "pocket"}))

    pct, n, cases = rates(runs, new)
    OUT.mkdir(exist_ok=True)
    pct.join(n, rsuffix="_n").to_csv(OUT / "table2_hit_rate_by_probe_and_pocket.csv",
                                     float_format="%.2f")

    from matplotlib.colors import LinearSegmentedColormap, to_hex
    cmap = LinearSegmentedColormap.from_list("green_pastel", GREEN_PASTEL)
    lo = np.floor(pct.min().min() / 5) * 5
    hi = np.ceil(pct.max().max() / 5) * 5
    colors = pct.map(lambda x: to_hex(cmap((x - lo) / (hi - lo))))
    note = (f"Hit: probe heavy atom ≤ {CUT:g} Å from a crystal-ligand heavy atom "
            "(Cα superposition on the holo crystal).\nBoltz sample 0; 1 probe copy. "
            "Apo and holo predictions pooled (hits / predictions).\nCases (apo+holo): "
            + ", ".join(f"{LABELS[p].lower()} {cases[p]['apo']}+{cases[p]['holo']}" for p in POCKETS)
            + f".\nShading: {lo:.0f} % (lightest) to {hi:.0f} % (darkest).")
    draw_table(pct.map(lambda v: "–" if pd.isna(v) else f"{v:.1f}").astype(object),
               "Hit rate per prediction (%), by probe and pocket type — apo + holo pooled",
               OUT / "table2_hit_rate_by_probe_and_pocket.png", note=note, bold_last_col=False,
               first_col_w=2.0, col_w=1.15, cell_colors=colors)

    # Comparacion con la clasificacion vieja, para ver que se movio
    pct_old, n_old, cases_old = rates(runs, old)
    cmp = pd.concat({"new": pct, "old": pct_old.reindex(pct.index), "diff": pct - pct_old.reindex(pct.index)},
                    axis=1)
    cmp.to_csv(OUT / "table2_old_vs_new.csv", float_format="%.1f")

    print("Clasificacion NUEVA\n", pct.round(1).to_string(), sep="")
    print("\nn por celda\n", n.to_string(), sep="")
    print("\nCasos (apo+holo):", {p: f"{cases[p]['apo']}+{cases[p]['holo']}" for p in POCKETS})
    print("\nDiferencia vs clasificacion vieja (puntos porcentuales)\n",
          (pct - pct_old.reindex(pct.index)).round(1).to_string(), sep="")
    print(f"\n{OUT}/table2_hit_rate_by_probe_and_pocket.png")


if __name__ == "__main__":
    main()

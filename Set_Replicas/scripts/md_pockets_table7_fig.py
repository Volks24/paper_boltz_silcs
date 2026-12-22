#!/usr/bin/env python3
"""Rinde la Tabla 7 recalculada (criterio parejo + azar) con el estilo de las demas tablas.

La Tabla 7 del documento de comparacion con MD es una imagen pegada, generada con
scripts/md_pockets_table.py y silc_boltz.tables.draw_table. Esta version la rehace con:

  - el MISMO umbral T barrido para los dos metodos (la original mezclaba 7 A para MD con
    2,5 A para AISM, que no son comparables)
  - la fila del azar: probabilidad hipergeometrica exacta de acertar eligiendo N bolsillos al
    azar de la lista del sistema, promediada sobre los casos. Sin ella, "28/28 en toda la
    lista" se lee como artefacto del umbral.

  python scripts/md_pockets_table7_fig.py

Necesita results_dinamicas/md_pockets.csv, probe_copies.csv y probe_runs.csv.
Salida: results_paper/dinamicas/t7_md_vs_aism_matched.{png,csv}
"""
import sys
from math import comb
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from silc_boltz.tables import draw_table  # noqa: E402

RES = ROOT / "results_dinamicas"
OUT = ROOT / "results_paper" / "dinamicas"
CUTS = [2.5, 3.0, 4.0, 5.0, 6.0, 7.0]
TOPS = [1, 3, 5]


def chance(M, K, N):
    N = min(N, M)
    if K <= 0 or M <= 0:
        return 0.0
    if M - K < N:
        return 1.0
    return 1.0 - comb(M - K, N) / comb(M, N)


def main():
    md = pd.read_csv(RES / "md_pockets.csv").drop_duplicates(["case_id", "pocket_id"])
    md = md.dropna(subset=["d_center_lig"])
    cases = sorted(md.case_id.unique())
    n = len(cases)

    cop = pd.read_csv(RES / "probe_copies.csv")
    rr = pd.read_csv(RES / "probe_runs.csv", usecols=["run", "model", "status", "case_id", "probe"])
    c = cop.merge(rr, on=["run", "model"])
    c = c[(c.status == "ok") & (c.model == 0)]
    ai = c.groupby(["probe", "case_id"], as_index=False).min_dist.min()

    M = md.groupby("case_id").size().reindex(cases)
    rows = {}
    for T in CUTS:
        near = md[md.d_center_lig <= T]
        best = near.groupby("case_id").pocket_rank.min().reindex(cases)
        K = near.groupby("case_id").size().reindex(cases).fillna(0).astype(int)
        col = {}
        for N in TOPS:
            col[f"   · the top {N}" if N > 1 else "   · the top-ranked pocket only"] = \
                100 * (best <= N).sum() / n
        col["   · all of them"] = 100 * best.notna().sum() / n
        for N in TOPS:
            lab = f"   · {N} pocket{'s' if N > 1 else ''} at random"
            col[lab] = 100 * sum(chance(int(M[k]), int(K[k]), N) for k in cases) / n
        for probe, lab in (("phenol", "   · phenol, 1 copy"),
                           ("acetate", "   · acetate, 1 copy"),
                           ("phenolacetate", "   · phenol + acetate (mixture)")):
            s = ai[ai.probe == probe]
            col[lab] = 100 * (s.min_dist <= T).sum() / len(s) if len(s) else float("nan")
        rows[f"{T:g} Å"] = col

    order = ["Mixed-solvent MD — pockets inspected",
             "   · the top-ranked pocket only", "   · the top 3", "   · the top 5",
             "   · all of them",
             "Random pocket selection (chance)",
             "   · 1 pocket at random", "   · 3 pockets at random", "   · 5 pockets at random",
             "AISM (Boltz) — a single prediction",
             "   · phenol, 1 copy", "   · acetate, 1 copy", "   · phenol + acetate (mixture)"]

    df = pd.DataFrame(rows).reindex(order)
    df.index.name = "Method"
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "t7_md_vs_aism_matched.csv", float_format="%.1f")

    show = df.map(lambda v: "" if pd.isna(v) else f"{v:.1f}")
    show.index.name = "Method"
    note = (f"The {n} cryptic apo/holo pairs; entries are the percentage of pairs in which the "
            f"site was found.\nThe true site is the holo crystal ligand superposed on the "
            f"minimized MD protein by Cα (median\nRMSD 0.59 Å, identity 1.000). The same "
            f"threshold T is applied to both methods: for MD, a ligand\nheavy atom within T of "
            f"the centre of one of the N top-ranked pockets (11–46 pockets per system,\nmedian "
            f"28); for AISM, a probe heavy atom within T of a ligand heavy atom (apo sequence and "
            f"the\nprobes only, one copy, Boltz-2 sample 0). The two markers differ in kind — a "
            f"cavity centre against\nan atom — so no single T equalises them, which is why the "
            f"whole range is shown. Chance is the\nexact hypergeometric probability of hitting "
            f"the site by drawing N pockets at random from each\nsystem's own list, averaged over "
            f"systems.")
    draw_table(show, "Finding the cryptic site at matched criteria: mixed-solvent MD vs AISM",
               OUT / "t7_md_vs_aism_matched.png", bold_last_col=False,
               first_col_w=4.8, col_w=0.95, note=note)
    print(df.to_string(float_format=lambda v: f"{v:.1f}"))
    print(f"\n{OUT / 't7_md_vs_aism_matched.png'}\n{OUT / 't7_md_vs_aism_matched.csv'}")


if __name__ == "__main__":
    main()

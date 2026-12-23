#!/usr/bin/env python3
"""Complementariedad entre sondas, rehecha con la clasificacion nueva (Dic).

Pares, trios y curva acumulada de sondas. Mismo criterio que
Set_Replicas/scripts/probe_pairs.py (fuente de las Tables S5/S6 del SI enviado) y probe_union.py (Figura S3):
QC de config, corte 2.5 A, muestra 0 de Boltz, 1 copia, apo + holo juntos.
Para cada combinacion entran solo los casos donde se corrieron todas sus sondas; la
combinacion acierta si alguna de ellas acierta.

Control de 2 intentos con la misma sonda: muestras 0 o 1 de Boltz.

  python scripts/07_probe_combos.py          # clasificacion nueva
  python scripts/07_probe_combos.py --old    # control: reproduce lo publicado

Salidas (Set_Paper/results_paper/):
  tableS_probe_pairs.csv / .png     las 28 parejas por tipo de bolsillo, con la ganancia
  tableS_probe_triples.csv          los 56 trios
  combos_summary.txt                los numeros sueltos que cita el texto
"""
import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import LinearSegmentedColormap, to_hex

PAPER = Path(__file__).resolve().parents[1]
REPL = PAPER.parent / "Set_Replicas"
sys.path.insert(0, str(REPL / "src"))
from silc_boltz.tables import draw_table  # noqa: E402

NEW_CLS = PAPER / "clasification" / "resumen_sistemas_clasificacion_Dic.csv"
OLD_CLS = REPL / "clasification" / "resumen_sistemas_clasificacion(2).csv"
POCKETS = ["rigid", "flexible", "cryptic"]
LABELS = {"rigid": "Rigid", "flexible": "Flexible", "cryptic": "Cryptic", "all": "All"}
GREEN_PASTEL = ["#f4faf3", "#d6efd2", "#b4e0ac", "#8ecd85", "#6db865"]
CUT = 2.5
OUT = PAPER / "results_paper"


def load(s, cls):
    qc = yaml.safe_load(open(REPL / "config" / f"{s}.yaml"))["qc"]
    r = pd.read_csv(REPL / f"results_{s}" / "probe_runs.csv")
    st = pd.read_csv(REPL / f"results_{s}" / "reference_sites.csv")
    good = set(st.loc[st.lig_match.isin(qc["lig_match_ok"]), "case_id"])
    r = r[r.status.eq("ok") & r.case_id.isin(good) & (r.align_rmsd <= qc["max_align_rmsd"])
          & (r.seq_identity >= qc["min_seq_identity"]) & (r.conc == 1)].copy()
    r = r.merge(cls, on="case_id")
    r = r[r.pocket.isin(POCKETS)]
    r["hit"] = r.best_min_dist <= CUT
    r["key"] = s + "|" + r.case_id
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", action="store_true", help="control: clasificacion vieja")
    args = ap.parse_args()

    cls = (pd.read_csv(OLD_CLS if args.old else NEW_CLS, usecols=["system", "classification"])
           .rename(columns={"system": "case_id", "classification": "pocket"}))
    runs = pd.concat([load(s, cls) for s in ("apo", "holo")])
    pocket = runs.groupby("key").pocket.first()

    h0 = runs[runs.model == 0].pivot(index="key", columns="probe", values="hit").astype("boolean")
    sub = runs[runs.model.isin([0, 1])]
    h01 = sub.groupby(["key", "probe"]).hit.any().unstack().astype("boolean")
    h01 = h01.where(sub.groupby(["key", "probe"]).size().unstack() == 2)
    probes = h0.mean().sort_values(ascending=False).index.tolist()

    def rate(hit, n_mask):
        out = {}
        for p in POCKETS + ["all"]:
            sel = (pocket.reindex(n_mask.index) == p) | (p == "all")
            n = int(n_mask[sel].sum())
            out[p] = 100 * hit[sel].sum() / n if n else np.nan
            out[p + "_n"] = n
        return out

    def combo(ps, table=None):
        t = h0 if table is None else table
        ok = t[list(ps)].notna().all(axis=1)
        hit = t[list(ps)].fillna(False).any(axis=1) & ok
        return rate(hit, ok), ok

    rows = {}
    for a in probes:
        rows[a.capitalize()] = combo([a])[0] | {"kind": "single"}
        rows[f"{a.capitalize()} ×2 samples"] = combo([a], h01)[0] | {"kind": "x2"}
    for a, b in combinations(probes, 2):
        r, ok = combo([a, b])
        best = max(rate(h0[a].fillna(False) & ok, ok)["all"], rate(h0[b].fillna(False) & ok, ok)["all"])
        rows[f"{a.capitalize()} + {b.capitalize()}"] = r | {"kind": "pair", "gain": r["all"] - best}
    t = pd.DataFrame(rows).T
    t.index.name = "Probes"

    # trios
    tri = {}
    for a, b, c in combinations(probes, 3):
        r, ok = combo([a, b, c])
        best1 = max(rate(h0[p].fillna(False) & ok, ok)["all"] for p in (a, b, c))
        best2 = max(rate((h0[p].fillna(False) | h0[q].fillna(False)) & ok, ok)["all"]
                    for p, q in combinations((a, b, c), 2))
        tri[f"{a.capitalize()} + {b.capitalize()} + {c.capitalize()}"] = r | {"gain1": r["all"] - best1,
                                                                             "gain2": r["all"] - best2}
    tri = pd.DataFrame(tri).T.sort_values("all", ascending=False)
    tri.index.name = "Probes"

    # curva acumulada, agregado codicioso
    chosen, curve = [], []
    for _ in probes:
        best = max((p for p in probes if p not in chosen),
                   key=lambda p: combo(chosen + [p])[0]["all"])
        chosen.append(best)
        curve.append((len(chosen), best, combo(chosen)[0]["all"]))

    singles = t[t.kind == "single"]["all"].astype(float)
    pairs = t[t.kind == "pair"]
    lines = []
    lines.append("CLASIFICACION " + ("VIEJA (control)" if args.old else "NUEVA"))
    lines.append(f"sondas solas: {singles.min():.1f} - {singles.max():.1f} %")
    lines.append(f"pares:        {pairs['all'].astype(float).min():.1f} - {pairs['all'].astype(float).max():.1f} %")
    lines.append("\nmejores pares:")
    for i, r in pairs.sort_values("all", ascending=False).head(4).iterrows():
        lines.append(f"  {i:34s} {r['all']:.1f}  (gain +{r['gain']:.1f})")
    lines.append("\nganancia media sobre la mejor sonda del par, por bolsillo:")
    for p in POCKETS:
        g = [r[p] - max(rate(h0[a].fillna(False) & combo([a, b])[1], combo([a, b])[1])[p],
                        rate(h0[b].fillna(False) & combo([a, b])[1], combo([a, b])[1])[p])
             for (a, b), (_, r) in zip(combinations(probes, 2), pairs.iterrows())]
        lines.append(f"  {LABELS[p]:9s} +{np.mean(g):.1f} pp")
    lines.append("\ncontrol 2 muestras de la misma sonda (All):")
    for i, r in t[t.kind == "x2"].iterrows():
        lines.append(f"  {i:28s} {r['all']:.1f}")
    lines.append("\nmejores trios:")
    for i, r in tri.head(3).iterrows():
        lines.append(f"  {i:48s} {r['all']:.1f}  (vs mejor par +{r['gain2']:.1f})")
    lines.append("\ncurva acumulada (agregado codicioso):")
    for n, p, v in curve:
        lines.append(f"  {n} sondas  (+{p:15s}) {v:.1f} %")
    txt = "\n".join(lines)
    print(txt)
    if args.old:
        return

    OUT.mkdir(exist_ok=True)
    (OUT / "combos_summary.txt").write_text(txt + "\n")
    t.to_csv(OUT / "tableS_probe_pairs.csv")
    tri.to_csv(OUT / "tableS_probe_triples.csv")

    cmap = LinearSegmentedColormap.from_list("green_pastel", GREEN_PASTEL)
    pk = POCKETS + ["all"]
    show = pairs.sort_values("gain", ascending=False)
    v = show[pk].astype(float)
    # escala comun a las dos tablas, para poder compararlas de un vistazo
    allv = pd.concat([v, tri[pk].astype(float)])
    lo, hi = np.floor(allv.min().min() / 5) * 5, np.ceil(allv.max().max() / 5) * 5
    fmt = v.map(lambda x: "–" if pd.isna(x) else f"{x:.1f}").astype(object)
    fmt["Gain"] = [f"+{g:.1f}" for g in show.gain]
    colors = v.map(lambda x: to_hex(cmap((x - lo) / (hi - lo))) if pd.notna(x) else None)
    colors["Gain"] = None
    fmt.columns = colors.columns = [LABELS[p] for p in pk] + ["Gain"]
    fmt.index.name = "Probes"
    note = (f"Hit: probe heavy atom ≤ {CUT:g} Å from a crystal-ligand heavy atom (Cα superposition on the holo "
            "crystal).\nBoltz sample 0; 1 probe copy; apo and holo pooled. Pair: hit if either probe hits; only cases "
            "where both probes were run.\nGain: pair minus the better probe of the pair alone (All, same cases); rows "
            f"sorted by gain.\nShading: {lo:.0f} % (lightest) to {hi:.0f} % (darkest).")
    draw_table(fmt, "Hit rate (%) with two probes combined, by pocket type — apo + holo pooled",
               OUT / "tableS_probe_pairs.png", note=note, bold_last_col=False,
               first_col_w=3.0, col_w=1.0, cell_colors=colors)

    # los 56 trios
    st = tri.sort_values("gain1", ascending=False)
    v3 = st[pk].astype(float)
    f3 = v3.map(lambda x: f"{x:.1f}").astype(object)
    f3["Gain vs 1"] = [f"+{g:.1f}" for g in st.gain1]
    f3["Gain vs 2"] = [f"+{g:.1f}" for g in st.gain2]
    c3 = v3.map(lambda x: to_hex(cmap((x - lo) / (hi - lo))) if pd.notna(x) else None)
    c3["Gain vs 1"] = c3["Gain vs 2"] = None
    f3.columns = c3.columns = [LABELS[p] for p in pk] + ["Gain vs 1", "Gain vs 2"]
    f3.index.name = "Probes"
    draw_table(f3, "Hit rate (%) with three probes combined, by pocket type — apo + holo pooled",
               OUT / "tableS_probe_triples.png", bold_last_col=False, first_col_w=4.2,
               col_w=[1.0, 1.0, 1.0, 1.0, 1.15, 1.15], cell_colors=c3,
               note=(f"Hit: probe heavy atom ≤ {CUT:g} Å from a crystal-ligand heavy atom (Cα superposition on the "
                     "holo crystal).\nBoltz sample 0; 1 probe copy; apo and holo pooled. Triple: hit if any of the "
                     "three probes hits; only cases where all three were run.\nGain vs 1: triple minus the best "
                     "single probe of the triple; Gain vs 2: triple minus the best pair within the triple (All, same "
                     f"cases).\nRows sorted by Gain vs 1. Shading: {lo:.0f} % (lightest) to {hi:.0f} % (darkest), "
                     "same scale as the pairs table."))

    # matriz 8x8: diagonal = sonda sola, fuera de la diagonal = el par
    m = pd.DataFrame(index=[p.capitalize() for p in probes], columns=[p.capitalize() for p in probes],
                     dtype=float)
    for a in probes:
        m.loc[a.capitalize(), a.capitalize()] = t.loc[a.capitalize(), "all"]
    for a, b in combinations(probes, 2):
        v = t.loc[f"{a.capitalize()} + {b.capitalize()}", "all"]
        m.loc[a.capitalize(), b.capitalize()] = m.loc[b.capitalize(), a.capitalize()] = v
    m.index.name = "Probe"
    m.to_csv(OUT / "tableS_probe_pairs_matrix.csv", float_format="%.1f")
    lo2, hi2 = np.floor(m.min().min() / 5) * 5, np.ceil(m.max().max() / 5) * 5
    draw_table(m.map(lambda x: f"{x:.1f}"),
               "Hit rate (%) with two probes combined — all pockets, apo + holo pooled",
               OUT / "tableS_probe_pairs_matrix.png", bold_last_col=False, first_col_w=1.7, col_w=1.0,
               cell_colors=m.map(lambda x: to_hex(cmap((x - lo2) / (hi2 - lo2)))),
               note=("Diagonal: the probe alone. Off-diagonal: hit if either probe hits, over the cases where both "
                     "were run.\nBoltz sample 0; 1 probe copy; apo and holo pooled. "
                     f"Shading: {lo2:.0f} % (lightest) to {hi2:.0f} % (darkest)."))
    print(f"\n{OUT}/tableS_probe_pairs.png\n{OUT}/tableS_probe_triples.png"
          f"\n{OUT}/tableS_probe_pairs_matrix.png")


if __name__ == "__main__":
    main()

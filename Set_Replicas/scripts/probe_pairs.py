#!/usr/bin/env python3
"""Combinaciones de 2 sondas: % de acierto si se corren las dos y basta con que una acierte.

Mismo criterio que t03_by_pocket_1copy_pooled_heatmap: QC de config, corte 2.5 A, muestra 0
de Boltz, 1 copia, apo + holo juntos (aciertos / predicciones sumados).

Para cada par (A, B) entran solo los casos (set, caso) donde se corrieron A y B; el par acierta
si A o B acierta. Se compara contra la mejor sonda sola del par en esos mismos casos.

Referencia justa (2 intentos con la misma sonda): sonda sola con muestras 0 o 1 de Boltz.

Salidas (results_paper/summary/):
  t23_probe_pairs.png/.csv          las 28 parejas + sondas solas, por tipo de bolsillo
  t23_probe_pairs_matrix.png/.csv   matriz 8x8 (todos los bolsillos): diagonal = sonda sola
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import LinearSegmentedColormap, to_hex

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from silc_boltz.tables import draw_table  # noqa: E402
from summary_tables import COMMON_NOTE, GREEN_PASTEL, POCKETS, POCKET_LABELS, CUT, pct  # noqa: E402

OUT = ROOT / "results_paper" / "summary"
SETS = ["apo", "holo"]


def load(s):
    cfg = yaml.safe_load(open(ROOT / "config" / f"{s}.yaml"))
    qc = cfg["qc"]
    r = pd.read_csv(ROOT / f"results_{s}" / "probe_runs.csv")
    st = pd.read_csv(ROOT / f"results_{s}" / "reference_sites.csv")
    good = set(st.loc[st.lig_match.isin(qc["lig_match_ok"]), "case_id"])
    r = r[r.status.eq("ok") & r.case_id.isin(good) & (r.align_rmsd <= qc["max_align_rmsd"])
          & (r.seq_identity >= qc["min_seq_identity"]) & (r.conc == 1)].copy()
    cls = pd.read_csv(ROOT / "config" / cfg["pocket_classification"], usecols=["system", "classification"])
    r = r.merge(cls.rename(columns={"system": "case_id", "classification": "pocket"}), on="case_id")
    r = r[r.pocket.isin(POCKETS)]
    r["hit"] = r.best_min_dist <= CUT
    r["key"] = s + "|" + r.case_id
    return r


def main():
    runs = pd.concat([load(s) for s in SETS])
    pocket = runs.groupby("key").pocket.first()
    # aciertos por (caso, sonda): muestra 0, y muestra 0 o 1 (2 intentos de la misma sonda)
    h0 = runs[runs.model == 0].pivot(index="key", columns="probe", values="hit").astype("boolean")
    h01 = runs[runs.model.isin([0, 1])].groupby(["key", "probe"]).hit.any().unstack()
    h01 = h01.astype("boolean").where(runs[runs.model.isin([0, 1])].groupby(["key", "probe"]).size().unstack() == 2)
    probes = h0.mean().sort_values(ascending=False).index.tolist()

    def rate(mask_hit, mask_n):
        out = {}
        for p in POCKETS + ["all"]:
            sel = (pocket.reindex(mask_n.index) == p) | (p == "all")
            n = int(mask_n[sel].sum())
            out[p] = 100 * mask_hit[sel].sum() / n if n else np.nan
            out[p + "_n"] = n
        return out

    rows = {}
    for a in probes:
        ok = h0[a].notna()
        rows[a.capitalize()] = rate(h0[a].fillna(False) & ok, ok) | {"kind": "single"}
        ok2 = h01[a].notna()
        rows[f"{a.capitalize()} ×2 samples"] = rate(h01[a].fillna(False) & ok2, ok2) | {"kind": "x2"}
    for a, b in combinations(probes, 2):
        ok = h0[a].notna() & h0[b].notna()
        both = (h0[a].fillna(False) | h0[b].fillna(False)) & ok
        r = rate(both, ok)
        best = max(rate(h0[a].fillna(False) & ok, ok)["all"], rate(h0[b].fillna(False) & ok, ok)["all"])
        rows[f"{a.capitalize()} + {b.capitalize()}"] = r | {"kind": "pair", "gain": r["all"] - best}
    t = pd.DataFrame(rows).T
    t.index.name = "Probes"
    t.to_csv(OUT / "t23_probe_pairs.csv")

    cmap = LinearSegmentedColormap.from_list("green_pastel", GREEN_PASTEL)
    pk = POCKETS + ["all"]
    vals = t[pk].astype(float)
    lo, hi = np.floor(vals.min().min() / 5) * 5, np.ceil(vals.max().max() / 5) * 5
    shade = lambda x: to_hex(cmap((x - lo) / (hi - lo))) if pd.notna(x) else None

    # tabla: solo las 28 parejas, ordenadas por ganancia (sondas solas en t03)
    show = t[t.kind == "pair"].sort_values("gain", ascending=False)
    v = show[pk].astype(float)
    fmt = v.map(pct).astype(object)
    fmt["Gain"] = ["" if k != "pair" else f"+{g:.1f}" for k, g in zip(show.kind, show.gain)]
    colors = v.map(shade)
    colors["Gain"] = None
    fmt.columns = [POCKET_LABELS[p] for p in pk] + ["Gain"]
    colors.columns = fmt.columns
    fmt.index.name = "Probes"
    x2 = t[t.kind == "x2"]
    note = (COMMON_NOTE + "\nBoltz sample 0; 1 probe copy; apo and holo predictions pooled. Pair: hit if either probe "
            "hits;\nonly cases where both probes were run. Gain: pair minus the better probe of the pair alone "
            "(All, same cases); rows sorted by gain.\nReference, same probe twice (Boltz samples 0 or 1), All: "
            + ", ".join(f"{i.split()[0]} {r['all']:.1f}" for i, r in x2.iloc[:4].iterrows()) + ",\n"
            + ", ".join(f"{i.split()[0]} {r['all']:.1f}" for i, r in x2.iloc[4:].iterrows()) + ".\n"
            + f"Shading: {lo:.0f} % (lightest) to {hi:.0f} % (darkest).")
    draw_table(fmt, "Hit rate (%) with two probes combined, by pocket type — apo + holo pooled",
               OUT / "t23_probe_pairs.png", note=note, bold_last_col=False, first_col_w=3.0, col_w=1.0,
               cell_colors=colors, group_rules=False)
    print("t23_probe_pairs.png")

    # matriz 8x8 (All)
    labs = [p.capitalize() for p in probes]
    m = pd.DataFrame(np.nan, index=labs, columns=labs)
    for i, a in enumerate(labs):
        m.loc[a, a] = t.loc[a, "all"]
        for b in labs[i + 1:]:
            m.loc[a, b] = m.loc[b, a] = t.loc[f"{a} + {b}", "all"]
    m.index.name = "Probe"
    m.to_csv(OUT / "t23_probe_pairs_matrix.csv")
    draw_table(m.map(pct).astype(object), "Hit rate (%) with two probes combined, all pockets — apo + holo pooled",
               OUT / "t23_probe_pairs_matrix.png", bold_last_col=False, first_col_w=2.0, col_w=1.6,
               cell_colors=m.map(shade),
               note=COMMON_NOTE + "\nDiagonal: probe alone. Off-diagonal: hit if either probe hits (same cases). "
                    "Boltz sample 0; 1 copy.\n" + f"Shading: {lo:.0f} % (lightest) to {hi:.0f} % (darkest).")
    print("t23_probe_pairs_matrix.png")
    print(t[["all", "all_n", "gain"]].sort_values("all", ascending=False).round(1).to_string())
    triples(h0, pocket, probes, pk, shade, lo, hi)
    best_k(h0, pocket, probes, pk, shade, lo, hi)


def best_k(h0, pocket, probes, pk, shade, lo, hi):
    """t25: mejor combinacion de k sondas (k = 1..8), por % de acierto en todos los bolsillos."""
    rows, prev = {}, None
    for k in range(1, len(probes) + 1):
        best = None
        for c in combinations(probes, k):
            ok = h0[list(c)].notna().all(axis=1)
            hit = h0.loc[ok, list(c)].fillna(False).any(axis=1)
            pkt = pocket.reindex(hit.index)
            r = {p: 100 * hit[(pkt == p) | (p == "all")].mean() for p in pk} | {"n": int(ok.sum()), "combo": c}
            if best is None or r["all"] > best["all"]:
                best = r
        added = best["combo"] if prev is None else [a for a in best["combo"] if a not in prev["combo"]]
        rows[k] = best | {"probes": " + ".join(a.capitalize() for a in best["combo"]),
                          "added": ", ".join(a.capitalize() for a in added),
                          "gain": np.nan if prev is None else best["all"] - prev["all"]}
        prev = best
    t = pd.DataFrame(rows).T
    t.index.name = "k"
    t.drop(columns="combo").to_csv(OUT / "t25_best_k_probes.csv")
    v = t[pk].astype(float)
    fmt = v.map(pct).astype(object)
    fmt.insert(0, "Added probe(s)", t["added"])
    fmt["Gain"] = ["" if pd.isna(g) else f"+{g:.1f}" for g in t.gain]
    colors = v.map(shade)
    colors.insert(0, "Added probe(s)", None)
    colors["Gain"] = None
    fmt.columns = colors.columns = ["Added probe(s)"] + [POCKET_LABELS[p] for p in pk] + ["Gain"]
    fmt.index = [f"{k} probe{'s' if k > 1 else ''}" for k in t.index]
    colors.index = fmt.index
    fmt.index.name = "Probes"
    draw_table(fmt, "Best combination of k probes: hit rate (%) by pocket type — apo + holo pooled",
               OUT / "t25_best_k_probes.png", bold_last_col=False, first_col_w=1.4,
               col_w=[3.0, 0.95, 0.95, 0.95, 0.95, 0.85], cell_colors=colors, text_cols=False,
               note=COMMON_NOTE + "\nFor each k, the combination of k probes with the highest hit rate (All); hit if any "
                    "probe hits; only cases where\nall k probes were run. Added probe(s): probes added to the best "
                    "combination of k−1 (the best combinations are nested).\nGain: All minus the best combination of "
                    "k−1. Boltz sample 0; 1 probe copy. "
                    + f"Shading: {lo:.0f} % (lightest) to {hi:.0f} % (darkest).")
    print("t25_best_k_probes.png")
    print(t[["probes", "all", "gain"]].to_string())


def triples(h0, pocket, probes, pk, shade, lo, hi):
    """t24: las 56 combinaciones de 3 sondas, mismo criterio que t23 (misma escala de color)."""
    def rate(combo, ok):
        hit = h0.loc[ok, list(combo)].fillna(False).any(axis=1)
        pkt = pocket.reindex(hit.index)
        return {p: 100 * hit[(pkt == p) | (p == "all")].mean() for p in pk}

    rows = {}
    for c in combinations(probes, 3):
        ok = h0[list(c)].notna().all(axis=1)          # mismos casos para el trio, sus pares y sus sondas
        r = rate(c, ok)
        single = max(rate((a,), ok)["all"] for a in c)
        pair = max(rate(p2, ok)["all"] for p2 in combinations(c, 2))
        rows[" + ".join(a.capitalize() for a in c)] = r | {"all_n": int(ok.sum()), "gain_single": r["all"] - single,
                                                            "gain_pair": r["all"] - pair}
    t = pd.DataFrame(rows).T.sort_values("gain_single", ascending=False)
    t.index.name = "Probes"
    t.to_csv(OUT / "t24_probe_triples.csv")

    v = t[pk].astype(float)
    fmt = v.map(pct).astype(object)
    fmt["Gain vs 1"] = [f"+{g:.1f}" for g in t.gain_single]
    fmt["Gain vs 2"] = [f"+{g:.1f}" for g in t.gain_pair]
    colors = v.map(shade)
    colors["Gain vs 1"] = colors["Gain vs 2"] = None
    fmt.columns = colors.columns = [POCKET_LABELS[p] for p in pk] + ["Gain vs 1", "Gain vs 2"]
    fmt.index.name = "Probes"
    note = (COMMON_NOTE + "\nBoltz sample 0; 1 probe copy; apo and holo predictions pooled. Triple: hit if any of the "
            "three probes hits;\nonly cases where all three probes were run. Gain vs 1: triple minus the best single "
            "probe of the triple;\nGain vs 2: triple minus the best pair within the triple (All, same cases). "
            "Rows sorted by Gain vs 1.\n" + f"Shading: {lo:.0f} % (lightest) to {hi:.0f} % (darkest), same scale as t23.")
    draw_table(fmt, "Hit rate (%) with three probes combined, by pocket type — apo + holo pooled",
               OUT / "t24_probe_triples.png", note=note, bold_last_col=False, first_col_w=4.2,
               col_w=[1.0, 1.0, 1.0, 1.0, 1.15, 1.15], cell_colors=colors)
    print("t24_probe_triples.png")
    print(t[["all", "gain_single", "gain_pair"]].sort_values("all", ascending=False).head(10).round(1).to_string())


if __name__ == "__main__":
    main()

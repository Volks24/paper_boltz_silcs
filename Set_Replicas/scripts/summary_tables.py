#!/usr/bin/env python3
"""Tablas PNG (+ CSV) del rastrillaje apo/holo y de la comparacion con los cristales.

Lee lo que ya generaron 01_build_index, 03_measure_probes, sweep_hits (2.5 y 3 A) y
compare_crystals en results_apo/ y results_holo/. Las comparaciones pareadas apo vs holo
y los resumenes de RMSD se calculan aca.

Salidas (results_paper/summary/):
  t01_dataset                 predicciones y casos por set y concentracion
  t02_hit_rate_overview       % acierto, todas las sondas: prediccion / copia, model_0 / 5 muestras
  t03_hit_rate_by_probe       % acierto por prediccion, por sonda
  t04_copy_rate_by_probe      % acierto por copia, por sonda
  t05_cutoff_2.5_vs_3         % acierto con 2.5 y 3 A
  t06_copies_on_ligand        cuantas copias de cada prediccion caen sobre el ligando
  t07_hit_rate_by_pocket      % acierto por tipo de bolsillo (prediccion y copia)
  t08_paired_apo_vs_holo      apo vs holo pareado (mismo caso, sonda y conc), por bolsillo
  t09_crystal_apo_vs_holo     RMSD entre los cristales apo y holo, por bolsillo
  t10_pred_vs_crystals        RMSD de la prediccion contra cada cristal (cristales distintos)
  t11_holo_like_cases         % de casos mas parecidos al holo y % acierto segun parecido
  t27_copy_occupancy          ocupacion del sitio con 1/3/5 copias (pares comunes): copias sobre el ligando
                              y destino de las copias
  t28_occupancy_by_lig_size   lo mismo segun el tamano del ligando (tercios de atomos pesados)
  t29_pocket_by_probe_group   % acierto por tipo de bolsillo, sondas agrupadas por quimica, y cambio vs rigido
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from silc_boltz.tables import draw_table  # noqa: E402

SETS = [("apo", "Apo sequence"), ("holo", "Holo sequence")]
CONCS = [1, 3, 5]
POCKETS = ["rigid", "flexible", "cryptic"]
POCKET_LABELS = {"rigid": "Rigid", "flexible": "Flexible", "cryptic": "Cryptic", "all": "All"}
CUT = 2.5
MIN_XTAL_DIFF = 1.0   # A, CA del bolsillo entre cristales apo y holo para la comparacion de RMSD
OUT = ROOT / "results_paper" / "summary"
COMMON_NOTE = f"Hit: probe heavy atom ≤ {CUT:g} Å from a crystal-ligand heavy atom (Cα superposition on the holo crystal)."


def conc_label(c):
    return f"{c} cop{'y' if c == 1 else 'ies'}"


def save(df, name, title, note, csv=None, **kw):
    (csv if csv is not None else df).to_csv(OUT / f"{name}.csv")
    draw_table(df, title, OUT / f"{name}.png", note=note, bold_last_col=False, **kw)
    print(f"{name}.png")


def pct(v):
    return "–" if pd.isna(v) else f"{v:.1f}"


def set_conc_cols():
    return [(s, c) for s, _ in SETS for c in CONCS], [(lab, len(CONCS)) for _, lab in SETS]


def sweep(s, cut=CUT):
    return pd.read_csv(ROOT / f"results_{s}" / "sweep" / f"sweep_{cut:g}A_long.csv")


def pick(d, **kw):
    for k, v in kw.items():
        d = d[d[k] == v]
    return d


MIN_N = 20   # celdas con menos predicciones se marcan con *


def probe_order():
    """Orden de sondas de la t03 (media de las 6 columnas, todos los bolsillos)."""
    t = pd.concat([pick(sweep(s), subset="all", level="prediction", samples="model_0", pocket="all")
                   .pivot(index="probe", columns="conc", values="pct_hit") for s, _ in SETS], axis=1)
    return t.drop(index="all").mean(axis=1).sort_values(ascending=False).index.tolist() + ["all"]


def by_probe_table(level, pocket="all"):
    cols, groups = set_conc_cols()
    tabs, ns = [], []
    for s, _ in SETS:
        d = pick(sweep(s), subset="all", level=level, samples="model_0", pocket=pocket)
        tabs.append(d.pivot(index="probe", columns="conc", values="pct_hit").rename(columns=lambda c: (s, c)))
        ns.append(d.pivot(index="probe", columns="conc", values="n").rename(columns=lambda c: (s, c)))
    order = probe_order()
    t = pd.concat(tabs, axis=1)[cols].reindex(order)
    n = pd.concat(ns, axis=1)[cols].reindex(order)
    fmt = t.map(pct).astype(object)
    if pocket != "all":
        fmt = fmt.where(n >= MIN_N, fmt + "*")
    fmt.index = ["All probes" if p == "all" else p.capitalize() for p in order]
    fmt.index.name = "Probe"
    fmt.columns = [conc_label(c) for _, c in cols]
    return fmt, t.join(n, rsuffix="_n"), groups


def load_qc_runs(s, qc):
    r = pd.read_csv(ROOT / f"results_{s}" / "probe_runs.csv")
    st = pd.read_csv(ROOT / f"results_{s}" / "reference_sites.csv")
    good = set(st[st.lig_match.isin(qc["lig_match_ok"])].case_id)
    return r[(r.status == "ok") & r.case_id.isin(good) & (r.align_rmsd <= qc["max_align_rmsd"])
             & (r.seq_identity >= qc["min_seq_identity"]) & (r.model == 0)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(ROOT / "config" / "apo.yaml"))
    cls = pd.read_csv(ROOT / "config" / cfg["pocket_classification"], usecols=["system", "classification"])
    cls = cls.rename(columns={"system": "case_id", "classification": "pocket"})
    cols, groups = set_conc_cols()

    # t01: dataset
    rows = {}
    for s, _ in SETS:
        i = pd.read_csv(ROOT / f"results_{s}" / "index.csv")
        i = i[i.model == 0]
        pairs = {c: set(zip(g.case_id, g.probe)) for c, g in i.groupby("conc")}
        common = set.intersection(*pairs.values())
        for c in CONCS:
            g = i[i.conc == c]
            rows[(s, c)] = {"Predictions (n)": len(g), "Cases (n)": g.case_id.nunique(),
                            "Different probes per case (mean)": len(g) / g.case_id.nunique(),
                            "Case–probe pairs in all three (n)": len(common)}
    t = pd.DataFrame(rows)[cols]
    fmt = t.apply(lambda r: r.map(lambda v: f"{v:.1f}" if "mean" in r.name else f"{v:,.0f}"), axis=1).astype(object)
    fmt.columns = [conc_label(c) for _, c in cols]
    fmt.index.name = "Boltz runs"
    save(fmt, "t01_dataset", "Boltz predictions by sequence source and probe copies", csv=t,
         note="Copies: molecules of the same probe in each Boltz run. One prediction = one Boltz run (case, probe, "
              "copies;\nsample 0 of 5). Different probes per case: distinct probe types run for a case at that number "
              "of copies. Before quality control.",
         first_col_w=3.2, col_w=0.95, col_groups=groups)

    # t02: overview
    spec = [("prediction", "model_0", "Per prediction, sample 0"),
            ("prediction", "any_of_5", "Per prediction, any of 5 samples"),
            ("prediction", "all_5", "Per prediction, 5 samples pooled"),
            ("copy", "model_0", "Per probe copy, sample 0"),
            ("copy", "all_5", "Per probe copy, 5 samples pooled")]
    rows = {}
    for subset, sub_lab in (("all", ""), ("common", " (common pairs)")):
        for level, samples, lab in spec:
            rows[lab + sub_lab] = {(s, c): pick(sweep(s), subset=subset, level=level, samples=samples,
                                                pocket="all", probe="all", conc=c).pct_hit.iloc[0]
                                   for s, _ in SETS for c in CONCS}
    t = pd.DataFrame(rows).T[cols]
    fmt = t.map(pct).astype(object)
    fmt.columns = [conc_label(c) for _, c in cols]
    fmt.index.name = "Hit rate (%)"
    save(fmt, "t02_hit_rate_overview", "Probe on the crystal ligand: hit rate (%), all probes", csv=t,
         note=COMMON_NOTE + "\nPer prediction = best copy. Common pairs: case–probe pairs predicted at 1, 3 and 5 copies.",
         first_col_w=4.1, col_w=0.95, col_groups=groups)

    # t03 / t04: por sonda
    for name, level, title in (("t03_hit_rate_by_probe", "prediction", "Hit rate per prediction (%), by probe"),
                               ("t04_copy_rate_by_probe", "copy", "Hit rate per probe copy (%), by probe")):
        fmt, t, g = by_probe_table(level)
        save(fmt, name, title, csv=t, first_col_w=1.9, col_w=0.95, col_groups=g,
             note=COMMON_NOTE + "\nBoltz sample 0; " + ("best copy of each prediction." if level == "prediction"
                                                       else "every probe copy counted separately."))

    # t03 por bolsillo: misma tabla para cada tipo de bolsillo
    for p in POCKETS:
        fmt, t, g = by_probe_table("prediction", p)
        nc = {s: pick(sweep(s), subset="all", level="prediction", samples="model_0", pocket=p, probe="all")
              .set_index("conc").n_cases for s, _ in SETS}
        cases = "; ".join(f"{lab.split()[0].lower()} {nc[s][1]}/{nc[s][3]}/{nc[s][5]}" for s, lab in SETS)
        save(fmt, f"t03_{p}", f"Hit rate per prediction (%), by probe — {POCKET_LABELS[p].lower()} pockets",
             csv=t, first_col_w=1.9, col_w=0.95, col_groups=g,
             note=COMMON_NOTE + f"\nBoltz sample 0; best copy of each prediction. Cases (1/3/5 copies): {cases}."
                  f"\n* fewer than {MIN_N} predictions.")

    # t03 por bolsillo, solo 1 copia: bolsillos lado a lado
    pcols = [(p, s) for p in POCKETS + ["all"] for s, _ in SETS]
    vals, ns = {}, {}
    for s, _ in SETS:
        d = pick(sweep(s), subset="all", level="prediction", samples="model_0", conc=1)
        for p in POCKETS + ["all"]:
            dp = d[d.pocket == p].set_index("probe")
            vals[(p, s)], ns[(p, s)] = dp.pct_hit, dp.n
    order = probe_order()
    t = pd.DataFrame(vals)[pcols].reindex(order)
    n = pd.DataFrame(ns)[pcols].reindex(order)
    fmt = t.map(pct).astype(object).where(n >= MIN_N, t.map(pct) + "*")
    fmt.index = ["All probes" if p == "all" else p.capitalize() for p in order]
    fmt.index.name = "Probe"
    fmt.columns = [s.capitalize() for _, s in pcols]
    nc = {(p, s): pick(sweep(s), subset="all", level="prediction", samples="model_0", pocket=p, probe="all",
                       conc=1).n_cases.iloc[0] for p, s in pcols}
    save(fmt, "t03_by_pocket_1copy", "Hit rate per prediction (%), by probe and pocket type — 1 probe copy",
         csv=t.join(n, rsuffix="_n"), first_col_w=1.9, col_w=0.8,
         col_groups=[(POCKET_LABELS[p], 2) for p in POCKETS + ["all"]],
         note=COMMON_NOTE + "\nBoltz sample 0. Apo / Holo: sequence given to Boltz. Cases (apo/holo): "
              + ", ".join(f"{POCKET_LABELS[p].lower()} {nc[(p, 'apo')]}/{nc[(p, 'holo')]}" for p in POCKETS) + ".")

    # t05: 2.5 vs 3 A
    rows = {}
    for level, lab in (("prediction", "Per prediction"), ("copy", "Per probe copy")):
        for cut in (2.5, 3.0):
            rows[f"{lab}, ≤ {cut:g} Å"] = {(s, c): pick(sweep(s, cut), subset="all", level=level, samples="model_0",
                                                        pocket="all", probe="all", conc=c).pct_hit.iloc[0]
                                           for s, _ in SETS for c in CONCS}
    t = pd.DataFrame(rows).T[cols]
    fmt = t.map(pct).astype(object)
    fmt.columns = [conc_label(c) for _, c in cols]
    fmt.index.name = "Hit rate (%)"
    save(fmt, "t05_cutoff_2.5_vs_3", "Hit rate (%) with a 2.5 Å and a 3 Å cutoff", csv=t,
         note="Minimum heavy-atom distance probe–crystal ligand. Boltz sample 0; all probes and pockets pooled.",
         first_col_w=2.6, col_w=0.95, col_groups=groups)

    # t06: copias sobre el ligando
    tabs = []
    for s, _ in SETS:
        d = pd.read_csv(ROOT / f"results_{s}" / "sweep" / f"sweep_{CUT:g}A_copies_hit.csv")
        tabs.append(d.pivot(index="n_copies_hit", columns="conc", values="pct").rename(columns=lambda c: (s, c)))
    t = pd.concat(tabs, axis=1)[cols].fillna(0)
    mean = {(s, c): (t[(s, c)] * t.index).sum() / 100 for s, c in cols}
    # sin copias posibles por encima de la concentracion: celda vacia
    fmt = pd.DataFrame({j: ["" if n > c else ("–" if v == 0 else f"{v:.1f}") for n, v in t[(s, c)].items()]
                        for j, (s, c) in enumerate(cols)}, index=[str(n) for n in t.index])
    fmt.loc["Mean copies on ligand"] = [f"{mean[k]:.2f}" for k in cols]
    fmt.columns = [conc_label(c) for _, c in cols]
    fmt.index.name = "Copies on ligand"
    save(fmt, "t06_copies_on_ligand", "Probe copies on the crystal ligand per prediction (% of predictions)",
         csv=t, note=COMMON_NOTE + " Boltz sample 0.", first_col_w=2.3, col_w=0.95, col_groups=groups,
         group_rules=False)

    # t07: por bolsillo
    rows = {}
    for level, lab in (("prediction", "per prediction"), ("copy", "per copy")):
        for p in POCKETS + ["all"]:
            vals = {}
            for s, _ in SETS:
                d = pick(sweep(s), subset="all", level=level, samples="model_0", pocket=p, probe="all")
                for c in CONCS:
                    vals[(s, c)] = d[d.conc == c].pct_hit.iloc[0]
            rows[f"{POCKET_LABELS[p]}, {lab}"] = vals
    t = pd.DataFrame(rows).T[cols]
    fmt = t.map(pct).astype(object)
    fmt.columns = [conc_label(c) for _, c in cols]
    fmt.index.name = "Hit rate (%)"
    ncase = {s: pick(sweep(s), subset="all", level="prediction", samples="model_0", probe="all")
             .groupby(["pocket", "conc"]).n_cases.first() for s, _ in SETS}
    n_note = "\n".join(f"Cases (1/3/5 copies), {lab.lower()}: " + ", ".join(
        f"{POCKET_LABELS[p].lower()} {ncase[s][(p, 1)]}/{ncase[s][(p, 3)]}/{ncase[s][(p, 5)]}" for p in POCKETS)
        for s, lab in SETS)
    save(fmt, "t07_hit_rate_by_pocket", "Hit rate (%) by pocket type", csv=t, first_col_w=2.4, col_w=0.95,
         col_groups=groups,
         note=COMMON_NOTE + f"\nBoltz sample 0.\n{n_note}.")

    # t08: apo vs holo pareado
    k = ["case_id", "probe", "conc"]
    m = (load_qc_runs("apo", cfg["qc"])[k + ["best_min_dist"]]
         .merge(load_qc_runs("holo", cfg["qc"])[k + ["best_min_dist"]], on=k, suffixes=("_apo", "_holo"))
         .merge(cls, on="case_id"))
    rows = []
    for p in POCKETS + ["all"]:
        for c in CONCS + ["all"]:
            g = m[((m.pocket == p) | (p == "all")) & ((m.conc == c) | (c == "all"))]
            a, h = g.best_min_dist_apo <= CUT, g.best_min_dist_holo <= CUT
            sa, sh = int((a & ~h).sum()), int((~a & h).sum())
            rows.append(dict(pocket=p, conc=c, n=len(g), n_cases=g.case_id.nunique(), pct_apo=100 * a.mean(),
                             pct_holo=100 * h.mean(), both=int((a & h).sum()), only_apo=sa, only_holo=sh,
                             neither=int((~a & ~h).sum()),
                             mcnemar_p=binomtest(sa, sa + sh, 0.5).pvalue if sa + sh else np.nan))
    t = pd.DataFrame(rows)
    fmt = pd.DataFrame({
        "Pairs (n)": t.n.map("{:,}".format), "Apo (%)": t.pct_apo.map(pct), "Holo (%)": t.pct_holo.map(pct),
        "Both hit": t.both.astype(str), "Only apo": t.only_apo.astype(str), "Only holo": t.only_holo.astype(str),
        "Neither": t.neither.astype(str), "McNemar p": t.mcnemar_p.map(lambda v: "–" if pd.isna(v) else f"{v:.2f}")})
    fmt.index = [(POCKET_LABELS[p] if c == 1 or (p == "all" and c == 1) else "") + "" for p, c in zip(t.pocket, t.conc)]
    fmt.insert(0, "Copies", ["All" if c == "all" else str(c) for c in t.conc])
    fmt.index.name = "Pocket"
    save(fmt, "t08_paired_apo_vs_holo", "Apo vs holo sequence: paired hit rate (same case, probe and copies)",
         csv=t.set_index(["pocket", "conc"]), first_col_w=1.2, col_w=[0.75, 0.9, 0.85, 0.85, 0.85, 0.9, 0.9, 0.8, 1.1],
         group_rules=True,
         note=COMMON_NOTE + "\nBoltz sample 0. McNemar exact test on discordant pairs, without multiple-comparison correction.")

    # t09: cristales apo vs holo
    x = pd.read_csv(ROOT / "results_apo" / "crystal_rmsd" / "crystal_rmsd.csv").merge(cls, on="case_id")
    x = x[x.status == "ok"]
    rows = {}
    for p in POCKETS + ["all"]:
        g = x if p == "all" else x[x.pocket == p]
        rows[POCKET_LABELS[p]] = {"Cases (n)": len(g), "Cα global": g.rmsd_global.median(),
                                  "Cα pocket": g.rmsd_pocket.median(), "Pocket heavy atoms": g.rmsd_pocket_heavy.median(),
                                  f"Pocket Cα ≥ {MIN_XTAL_DIFF:g} Å (%)": 100 * (g.rmsd_pocket >= MIN_XTAL_DIFF).mean()}
    t = pd.DataFrame(rows).T
    fmt = t.apply(lambda col: col.map("{:,.0f}".format if col.name == "Cases (n)" else
                                      ("{:.1f}".format if "%" in col.name else "{:.2f}".format))).astype(object)
    fmt.index.name = "Pocket type"
    save(fmt, "t09_crystal_apo_vs_holo", "RMSD between the apo and holo crystal of each case (median, Å)", csv=t,
         first_col_w=1.5, col_w=[1.1, 1.15, 1.15, 1.85, 1.95],
         note="Apo chain superposed on the holo chain (Cα, iterative core). Pocket: holo residues ≤ 7 Å from the ligand.")

    # t10 / t11: prediccion contra cada cristal
    xd = x[["case_id", "rmsd_pocket"]].rename(columns={"rmsd_pocket": "x_pocket"})
    rows10, rows11 = {}, {}
    for s, lab in SETS:
        p = pd.read_csv(ROOT / f"results_{s}" / "crystal_rmsd" / "pred_rmsd.csv").merge(cls, on="case_id")
        p = p.merge(pd.read_csv(ROOT / f"results_{s}" / "crystal_rmsd" / "crystal_rmsd.csv")[["case_id", "rmsd_pocket"]]
                    .rename(columns={"rmsd_pocket": "x_pocket"}), on="case_id")
        p = p[(p.status_apo == "ok") & (p.status_holo == "ok") & (p.seq_identity_apo >= 0.9)
              & (p.seq_identity_holo >= 0.9) & (p.x_pocket >= MIN_XTAL_DIFF)]
        r = pd.read_csv(ROOT / f"results_{s}" / "probe_runs.csv")
        p = p.merge(r[r.model == 0][["run", "best_min_dist"]], on="run", how="left")
        per_case = p.groupby(["case_id", "pocket"]).delta_pocket_heavy.median().reset_index()
        for pk in POCKETS + ["all"]:
            g = p if pk == "all" else p[p.pocket == pk]
            cc = per_case if pk == "all" else per_case[per_case.pocket == pk]
            rows10[(lab.split()[0], POCKET_LABELS[pk])] = {
                "Pred. (n)": len(g), "Cases (n)": g.case_id.nunique(),
                "Cα vs apo": g.rmsd_pocket_apo.median(), "Cα vs holo": g.rmsd_pocket_holo.median(),
                "Heavy vs apo": g.rmsd_pocket_heavy_apo.median(), "Heavy vs holo": g.rmsd_pocket_heavy_holo.median(),
                "Closer to holo (%)": 100 * (g.delta_pocket_heavy > 0).mean()}
            holo_like = g.delta_pocket_heavy > 0
            hit = g.best_min_dist <= CUT
            rows11[(lab.split()[0], POCKET_LABELS[pk])] = {
                "Cases (n)": len(cc), "Closer to holo (%)": 100 * (cc.delta_pocket_heavy > 0).mean(),
                "Hit, holo-like (%)": 100 * hit[holo_like].mean(),
                "Hit, apo-like (%)": 100 * hit[~holo_like].mean()}
    note10 = (f"Cases whose apo and holo crystals differ by ≥ {MIN_XTAL_DIFF:g} Å (pocket Cα). Boltz sample 0, superposed "
              "on each crystal (Cα core).\nPocket: holo residues ≤ 7 Å from the ligand; heavy: all pocket heavy atoms. "
              "Closer to holo: lower heavy-atom pocket RMSD to holo.")
    for name, rows, title, w in (
            ("t10_pred_vs_crystals", rows10, "Predicted pocket vs apo and holo crystals (median RMSD, Å)",
             [0.95, 0.9, 1.1, 1.05, 1.15, 1.3, 1.35, 1.8]),
            ("t11_holo_like_cases", rows11, "Is the predicted pocket closer to the holo crystal?",
             [0.95, 1.1, 1.8, 1.75, 1.7])):
        t = pd.DataFrame(rows).T
        fmt = t.apply(lambda col: col.map("{:,.0f}".format if "(n)" in col.name else
                                          ("{:.1f}".format if "%" in col.name else "{:.2f}".format))).astype(object)
        fmt.insert(0, "Pocket", [pk for _, pk in t.index])
        fmt.index = [sq if pk == "Rigid" else "" for sq, pk in t.index]
        fmt.index.name = "Sequence"
        save(fmt, name, title, csv=t, first_col_w=1.15, col_w=w, text_cols=False, group_rules=True,
             note=note10 + ("" if name == "t10_pred_vs_crystals" else
                            f"\nCases: median over their predictions. Hit: best copy ≤ {CUT:g} Å from the ligand "
                            "(predictions)."))
    # t12: version compacta de t10, apo y holo lado a lado
    rows = {}
    for pk in POCKETS + ["all"]:
        row = {}
        for s, _ in SETS:
            r = rows10[(s.capitalize(), POCKET_LABELS[pk])]
            row.update({(s, "Cases (n)"): r["Cases (n)"], (s, "vs apo"): r["Heavy vs apo"],
                        (s, "vs holo"): r["Heavy vs holo"], (s, "Closer to holo (%)"): r["Closer to holo (%)"]})
        rows[POCKET_LABELS[pk]] = row
    t = pd.DataFrame(rows).T
    fmt = pd.DataFrame({c: t[c].map("{:,.0f}".format if "(n)" in c[1] else
                                    ("{:.1f}".format if "%" in c[1] else "{:.2f} Å".format)) for c in t.columns})
    fmt.columns = [c[1] for c in t.columns]
    fmt.index.name = "Pocket type"
    save(fmt, "t12_boltz_apo_or_holo", "Does the Boltz pocket look like the apo or the holo crystal?", csv=t,
         first_col_w=1.4, col_w=[0.95, 0.85, 0.85, 1.6] * 2,
         col_groups=[("Apo sequence given to Boltz", 4), ("Holo sequence given to Boltz", 4)],
         note=f"Median heavy-atom RMSD of the predicted pocket against each crystal. Cases whose apo and holo crystals "
              f"differ by ≥ {MIN_XTAL_DIFF:g} Å\n(pocket Cα). Pocket: holo residues ≤ 7 Å from the ligand. Boltz sample 0. "
              "Closer to holo: % of predictions with lower RMSD to holo than to apo.")
    # t13: holo-like / intermedia / apo-like / ninguna, segun la distancia apo-holo de cada caso (CA del bolsillo)
    cats = ["Holo-like", "Intermediate", "Apo-like", "Neither"]
    rows = {}
    for s, lab in SETS:
        x = (pd.read_csv(ROOT / f"results_{s}" / "crystal_rmsd" / "crystal_rmsd.csv")[["case_id", "rmsd_pocket"]]
             .rename(columns={"rmsd_pocket": "D"}))
        p = (pd.read_csv(ROOT / f"results_{s}" / "crystal_rmsd" / "pred_rmsd.csv").merge(x, on="case_id")
             .merge(cls, on="case_id"))
        p = p[(p.status_apo == "ok") & (p.status_holo == "ok") & (p.seq_identity_apo >= 0.9)
              & (p.seq_identity_holo >= 0.9) & (p.D >= MIN_XTAL_DIFF)]
        a, h, D = p.rmsd_pocket_apo, p.rmsd_pocket_holo, p.D
        p = p.assign(cat=np.select([(h <= D / 2) & (h < a), (a <= D / 2) & (a < h), (a < D) & (h < D)],
                                   ["Holo-like", "Apo-like", "Intermediate"], "Neither"),
                     pos=(h ** 2 - a ** 2 + D ** 2) / (2 * D ** 2))   # proyeccion: 0 = holo, 1 = apo
        for pk in POCKETS + ["all"]:
            g = p if pk == "all" else p[p.pocket == pk]
            pct_cat = g.cat.value_counts(normalize=True).reindex(cats, fill_value=0) * 100
            rows.setdefault(POCKET_LABELS[pk], {}).update(
                {(s, "n"): len(g), **{(s, c): pct_cat[c] for c in cats}, (s, "Position"): g.pos.median()})
    t = pd.DataFrame(rows).T
    shown = [(s, c) for s, _ in SETS for c in cats + ["Position"]]
    fmt = pd.DataFrame({c: t[c].map("{:.2f}".format if c[1] == "Position" else "{:.1f}".format) for c in shown})
    fmt.columns = [c[1] for c in shown]
    fmt.index.name = "Pocket type"
    n_note = "; ".join(f"{lab.split()[0].lower()} sequence: " + ", ".join(
        f"{pk.lower()} {int(t.loc[pk, (s, 'n')])}" for pk in [POCKET_LABELS[q] for q in POCKETS]) for s, lab in SETS)
    save(fmt, "t13_conformation_class", "Predicted pocket conformation relative to the apo and holo crystals (%)",
         csv=t, first_col_w=1.4, col_w=[1.0, 1.15, 0.9, 0.9, 0.9] * 2,
         col_groups=[("Apo sequence given to Boltz", 5), ("Holo sequence given to Boltz", 5)],
         note=f"Pocket Cα RMSD; D = apo–holo crystal distance (cases with D ≥ {MIN_XTAL_DIFF:g} Å). Holo-/Apo-like: ≤ D/2 "
              "from that crystal and closer to it than to the other;\nintermediate: < D from both; neither: the rest. "
              "Position: median projection on the holo (0) → apo (1) axis. Boltz sample 0.\n"
              f"Predictions: {n_note}.")
    residue_tables(cls)
    hotspot_tables()
    ti_ps_pooled_table()
    interaction_case_table()
    redundancy_table()
    model_tables()
    copy_heatmaps()
    pocket_heatmaps()
    any_copy_pooled_heatmap()
    any_copy_pooled_heatmap(subset="common")
    occupancy_tables()
    pocket_effect_by_group()
    specificity_common_tables()
    residue_overlap_tables()
    print(f"-> {OUT}")


def pocket_heatmaps():
    """t03_by_pocket_1copy con fondo verde pastel: apo, holo y combinada (misma escala)."""
    from matplotlib.colors import LinearSegmentedColormap, to_hex
    cmap = LinearSegmentedColormap.from_list("green_pastel", GREEN_PASTEL)
    order = probe_order()
    pk = POCKETS + ["all"]
    vals = {s: pick(sweep(s), subset="all", level="prediction", samples="model_0", conc=1)
            .pivot(index="probe", columns="pocket", values="pct_hit").reindex(order)[pk] for s, _ in SETS}
    lo = np.floor(min(v.min().min() for v in vals.values()) / 5) * 5
    hi = np.ceil(max(v.max().max() for v in vals.values()) / 5) * 5
    color = lambda d: d.map(lambda x: to_hex(cmap((x - lo) / (hi - lo))))
    labels = ["All probes" if p == "all" else p.capitalize() for p in order]
    nc = {(p, s): pick(sweep(s), subset="all", level="prediction", samples="model_0", pocket=p, probe="all",
                       conc=1).n_cases.iloc[0] for p in POCKETS for s, _ in SETS}
    base = COMMON_NOTE + "\nBoltz sample 0; 1 probe copy. "
    shade = f"Shading: {lo:.0f} % (lightest) to {hi:.0f} % (darkest), same scale in all versions."

    for s, lab in SETS:
        v = vals[s].copy()
        v.columns = [POCKET_LABELS[p] for p in pk]
        v.index = labels
        v.index.name = "Probe"
        save(v.map(pct).astype(object), f"t03_by_pocket_1copy_{s}_heatmap",
             f"Hit rate per prediction (%), by probe and pocket type — {lab.lower()}", csv=v,
             first_col_w=2.0, col_w=1.15, cell_colors=color(v),
             note=base + "Cases: " + ", ".join(f"{POCKET_LABELS[p].lower()} {nc[(p, s)]}" for p in POCKETS)
                  + ".\n" + shade)

    cols = [(p, s) for p in pk for s, _ in SETS]
    v = pd.DataFrame({(p, s): vals[s][p] for p, s in cols})[cols]
    v.index = labels
    v.index.name = "Probe"
    shown = v.copy()
    shown.columns = [s.capitalize() for _, s in cols]
    save(shown.map(pct).astype(object), "t03_by_pocket_1copy_heatmap",
         "Hit rate per prediction (%), by probe and pocket type — 1 probe copy", csv=v,
         first_col_w=1.9, col_w=0.8, col_groups=[(POCKET_LABELS[p], 2) for p in pk], cell_colors=color(shown),
         note=base + "Apo / Holo: sequence given to Boltz. Cases (apo/holo): "
              + ", ".join(f"{POCKET_LABELS[p].lower()} {nc[(p, 'apo')]}/{nc[(p, 'holo')]}" for p in POCKETS)
              + ".\n" + shade)

    # apo + holo juntos: aciertos / predicciones sumados (no promedio de porcentajes)
    d = pd.concat([pick(sweep(s), subset="all", level="prediction", samples="model_0", conc=1) for s, _ in SETS])
    g = d.groupby(["probe", "pocket"])[["n_hit", "n"]].sum()
    pooled = (100 * g.n_hit / g.n).unstack("pocket").reindex(order)[pk]
    npool = g.n.unstack("pocket").reindex(order)[pk]
    pooled.columns = [POCKET_LABELS[p] for p in pk]
    pooled.index = labels
    pooled.index.name = "Probe"
    npool.columns, npool.index = pooled.columns, pooled.index
    save(pooled.map(pct).astype(object), "t03_by_pocket_1copy_pooled_heatmap",
         "Hit rate per prediction (%), by probe and pocket type — apo + holo pooled", csv=pooled.join(npool, rsuffix="_n"),
         first_col_w=2.0, col_w=1.15, cell_colors=color(pooled),
         note=base + "Apo and holo predictions pooled (hits / predictions).\nCases (apo+holo): "
              + ", ".join(f"{POCKET_LABELS[p].lower()} {nc[(p, 'apo')]}+{nc[(p, 'holo')]}" for p in POCKETS)
              + ".\n" + shade)


GREEN_PASTEL =["#f4faf3", "#d6efd2", "#b4e0ac", "#8ecd85", "#6db865"]   # claro -> oscuro, un solo tono


def copy_heatmaps():
    """t04 separada en apo y holo, con fondo verde pastel segun el valor (misma escala en las dos)."""
    from matplotlib.colors import LinearSegmentedColormap, to_hex
    cmap = LinearSegmentedColormap.from_list("green_pastel", GREEN_PASTEL)
    order = probe_order()
    vals = {s: pick(sweep(s), subset="all", level="copy", samples="model_0", pocket="all")
            .pivot(index="probe", columns="conc", values="pct_hit").reindex(order)[CONCS] for s, _ in SETS}
    lo = np.floor(min(v.min().min() for v in vals.values()) / 5) * 5
    hi = np.ceil(max(v.max().max() for v in vals.values()) / 5) * 5
    for s, lab in SETS:
        v = vals[s].copy()
        v.columns = [conc_label(c) for c in CONCS]
        v.index = ["All probes" if p == "all" else p.capitalize() for p in v.index]
        v.index.name = "Probe"
        colors = v.map(lambda x: to_hex(cmap((x - lo) / (hi - lo))))
        save(v.map(pct).astype(object), f"t04_{s}_heatmap", f"Hit rate per probe copy (%), by probe — {lab.lower()}",
             csv=v, first_col_w=2.0, col_w=1.35, cell_colors=colors,
             note="Hit: probe heavy atom ≤ 2.5 Å from a crystal-ligand heavy atom\n(Cα superposition on the "
                  "holo crystal). Boltz sample 0; every probe copy counted\nseparately. Shading: "
                  f"{lo:.0f} % (lightest) to {hi:.0f} % (darkest), same scale for apo and holo.")

    # Version combinada (como la t04 original): apo y holo lado a lado
    v = pd.concat([vals[s] for s, _ in SETS], axis=1)
    v.columns = [conc_label(c) for _ in SETS for c in CONCS]
    v.index = ["All probes" if p == "all" else p.capitalize() for p in v.index]
    v.index.name = "Probe"
    colors = v.map(lambda x: to_hex(cmap((x - lo) / (hi - lo))))
    save(v.map(pct).astype(object), "t04_copy_rate_by_probe_heatmap", "Hit rate per probe copy (%), by probe",
         csv=pd.concat({lab: vals[s] for s, lab in SETS}, axis=1), first_col_w=1.9, col_w=1.05,
         col_groups=[(lab, len(CONCS)) for _, lab in SETS], cell_colors=colors,
         note=COMMON_NOTE + "\nBoltz sample 0; every probe copy counted separately. "
              f"Shading: {lo:.0f} % (lightest) to {hi:.0f} % (darkest).")


def any_copy_pooled_heatmap(subset="all"):
    """Como t04_apo_heatmap pero apo + holo juntos y acierto = al menos 1 copia en el sitio.
    subset="common": solo pares caso-sonda corridos con 1, 3 y 5 copias (-> ..._common_heatmap)."""
    from matplotlib.colors import LinearSegmentedColormap, to_hex
    cmap = LinearSegmentedColormap.from_list("green_pastel", GREEN_PASTEL)
    order = probe_order()
    common = subset == "common"
    d = pd.concat([pick(sweep(s), subset=subset, level="prediction", samples="model_0", pocket="all")
                   for s, _ in SETS])
    g = d.groupby(["probe", "conc"])[["n_hit", "n"]].sum()
    v = (100 * g.n_hit / g.n).unstack("conc").reindex(order)[CONCS]
    n = g.n.unstack("conc").reindex(order)[CONCS]
    lo, hi = np.floor(v.min().min() / 5) * 5, np.ceil(v.max().max() / 5) * 5
    for t in (v, n):
        t.columns = [conc_label(c) for c in CONCS]
        t.index = ["All probes" if p == "all" else p.capitalize() for p in order]
        t.index.name = "Probe"
    colors = v.map(lambda x: to_hex(cmap((x - lo) / (hi - lo))))
    na = n.loc["All probes"]
    if common:
        npn = n.drop(index="All probes").iloc[:, 0].astype(int)
        cases = ("Only case–probe pairs run with 1, 3 and 5 copies (same pairs in every\n"
                 f"column): {int(na.iloc[0])} predictions per column, {npn.min()}–{npn.max()} per probe.\n")
    else:
        cases = "Predictions (1/3/5 copies): " + "/".join(str(int(x)) for x in na) + ".\n"
    save(v.map(pct).astype(object), "t04_any_copy_pooled" + ("_common" if common else "") + "_heatmap",
         "Predictions with ≥ 1 copy on the site (%), " + ("common pairs" if common else "apo + holo"),
         csv=v.join(n, rsuffix="_n"), first_col_w=2.0, col_w=1.35, cell_colors=colors,
         note="Hit: ≥ 1 probe copy with a heavy atom ≤ 2.5 Å from a crystal-ligand\n"
              "heavy atom (Cα superposition on the holo crystal). Boltz sample 0;\n"
              "apo and holo predictions pooled. " + cases
              + f"Shading: {lo:.0f} % (lightest) to {hi:.0f} % (darkest).")


def occupancy_copies():
    """Copias (muestra 0, QC, bolsillos clasificados) de los pares caso-sonda comunes a 1/3/5 copias,
    apo + holo. Columnas extra: on_lig (<= CUT del ligando), where (on/site/outside), n_lig_atoms."""
    cfg = yaml.safe_load(open(ROOT / "config" / "apo.yaml"))
    cls = pd.read_csv(ROOT / "config" / cfg["pocket_classification"], usecols=["system", "classification"])
    ok = set(cls[cls.classification.isin(POCKETS)].system)
    out = []
    for s, _ in SETS:
        r = load_qc_runs(s, cfg["qc"])
        r = r[r.case_id.isin(ok)]
        common = set.intersection(*[set(zip(g.case_id, g.probe)) for _, g in r.groupby("conc")])
        r = r[[k in common for k in zip(r.case_id, r.probe)]]
        sz = pd.read_csv(ROOT / f"results_{s}" / "reference_sites.csv", usecols=["case_id", "n_lig_atoms"])
        c = pd.read_csv(ROOT / f"results_{s}" / "probe_copies.csv")
        c = c.merge(r[["run", "model", "case_id", "probe", "conc"]], on=["run", "model"]).merge(sz, on="case_id")
        out.append(c.assign(set=s))
    c = pd.concat(out, ignore_index=True)
    c["on_lig"] = c.min_dist <= CUT
    c["where"] = np.where(c.on_lig, "on", np.where(c.in_site, "site", "outside"))
    return c


def occupancy_rows(c):
    """Una fila por numero de copias: distribucion de copias sobre el ligando por prediccion,
    media entre las predicciones con >= 1, y destino de todas las copias (%)."""
    rows, ns = {}, {}
    for k in CONCS:
        cc = c[c.conc == k]
        per = cc.groupby(["set", "run"]).on_lig.sum()
        dist = per.value_counts(normalize=True).reindex(range(max(CONCS) + 1), fill_value=0) * 100
        row = {f"{i}": (dist[i] if i <= k else np.nan) for i in range(max(CONCS) + 1)}
        row["Mean (found)"] = per[per > 0].mean()
        where = cc["where"].value_counts(normalize=True) * 100
        row.update({"On ligand": where.get("on", 0), "Site, off ligand": where.get("site", 0),
                    "Outside site": where.get("outside", 0)})
        rows[conc_label(k)] = row
        ns[conc_label(k)] = len(per)
    return pd.DataFrame(rows).T, ns


def occupancy_tables():
    """t27 / t28: cuantas copias ocupan el sitio y adonde van las demas (pares comunes, apo + holo)."""
    c = occupancy_copies()
    groups = [("Predictions with n copies on the ligand (%)", max(CONCS) + 1), ("Copies on ligand", 1),
              ("All copies (%)", 3)]
    t, ns = occupancy_rows(c)
    show = t.map(pct).astype(object)
    show["Mean (found)"] = t["Mean (found)"].map(lambda v: f"{v:.2f}")
    show.index.name = "Copies per run"
    n = ns[conc_label(CONCS[0])]
    save(show, "t27_copy_occupancy", "Occupancy of the ligand site by probe copies, common pairs",
         csv=t.assign(n_predictions=pd.Series(ns)), first_col_w=1.6, col_w=[0.72] * 6 + [1.7, 1.15, 1.6, 1.35],
         col_groups=groups,
         note=f"Copy on the ligand: heavy atom ≤ {CUT:g} Å from a crystal-ligand heavy atom (Cα superposition on the "
              "holo crystal).\nSite, off ligand: not on the ligand but ≤ 4 Å from a site residue (residues ≤ 7 Å from "
              "the ligand).\nMean (found): copies on the ligand among predictions with at least one. Boltz sample 0; "
              f"apo and holo pooled;\nonly case–probe pairs run with 1, 3 and 5 copies ({n} predictions per row).")

    # t28: por tamano del ligando (tercios de atomos pesados, sobre las predicciones de 1 copia)
    sz = c[c.conc == 1].drop_duplicates(["set", "run"]).n_lig_atoms
    q1, q2 = (int(round(x)) for x in sz.quantile([1 / 3, 2 / 3]))
    bins = [(f"≤ {q1}", c.n_lig_atoms <= q1), (f"{q1 + 1}–{q2}", (c.n_lig_atoms > q1) & (c.n_lig_atoms <= q2)),
            (f"> {q2}", c.n_lig_atoms > q2)]
    rows, csv = [], []
    for lab, m in bins:
        t, ns = occupancy_rows(c[m])
        for k in CONCS[1:]:
            r = t.loc[conc_label(k)]
            rows.append({"Ligand heavy atoms": lab if k == CONCS[1] else "", "Copies per run": conc_label(k),
                         "Found (%)": pct(100 - r["0"]), "Mean on ligand (found)": f"{r['Mean (found)']:.2f}",
                         "≥ 3 on ligand (%)": pct(r[["3", "4", "5"]].sum()),
                         "Copies outside site (%)": pct(r["Outside site"]), "Predictions (n)": ns[conc_label(k)]})
            csv.append({**rows[-1], "Ligand heavy atoms": lab, **r.to_dict()})
    show = pd.DataFrame(rows).set_index("Ligand heavy atoms")
    save(show, "t28_occupancy_by_lig_size", "Site occupancy by ligand size, common pairs",
         csv=pd.DataFrame(csv).set_index("Ligand heavy atoms"), text_cols=False, group_rules=True,
         first_col_w=1.8, col_w=[1.3, 1.15, 2.2, 1.75, 2.2, 1.6],
         note="Ligands split into tertiles of heavy-atom count. Found: at least one copy on the ligand "
              f"(heavy atom ≤ {CUT:g} Å).\nMean on ligand: copies on the ligand among predictions in which the site "
              "was found. Boltz sample 0; apo and holo pooled;\nonly case–probe pairs run with 1, 3 and 5 copies.")


PROBE_GROUPS = [("Polar", ["acetamide", "acetonitrile"]), ("Charged", ["acetate", "methylammonium"]),
                ("Alcohol", ["ethanol", "isopropanol"]), ("Aromatic", ["phenol", "benzene"])]


def pocket_effect_by_group():
    """t29: % acierto por tipo de bolsillo (1 copia, todas las predicciones, apo + holo), sondas agrupadas
    por quimica, con la diferencia flexible - rigido y criptico - rigido (puntos porcentuales)."""
    d = pd.concat([pick(sweep(s), subset="all", level="prediction", samples="model_0", conc=1) for s, _ in SETS])
    g = d[d.pocket.isin(POCKETS)].groupby(["probe", "pocket"])[["n_hit", "n"]].sum()
    sign = lambda v: f"{v:+.1f}".replace("-", "−")
    rows, csv = [], []
    for grp, probes in PROBE_GROUPS:
        for i, pr in enumerate(["all"] + probes):
            gg = g.loc[probes].groupby("pocket").sum() if pr == "all" else g.loc[pr]
            r = 100 * gg.n_hit / gg.n
            rows.append({"Group": grp if i == 0 else "", "Probe": "Both" if pr == "all" else pr.capitalize(),
                         **{POCKET_LABELS[k]: pct(r[k]) for k in POCKETS},
                         "Flexible − rigid": sign(r["flexible"] - r["rigid"]),
                         "Cryptic − rigid": sign(r["cryptic"] - r["rigid"])})
            csv.append({"Group": grp, "Probe": pr, **{k: r[k] for k in POCKETS},
                        **{f"{k}_n": int(gg.n[k]) for k in POCKETS},
                        "flexible_minus_rigid": r["flexible"] - r["rigid"],
                        "cryptic_minus_rigid": r["cryptic"] - r["rigid"]})
    show = pd.DataFrame(rows).set_index("Group")
    save(show, "t29_pocket_by_probe_group", "Effect of pocket type by probe chemistry",
         csv=pd.DataFrame(csv).set_index("Group"), group_rules=True, first_col_w=1.5,
         col_w=[1.6, 0.95, 1.05, 1.0, 1.65, 1.6],
         note=COMMON_NOTE + "\nBoltz sample 0; 1 probe copy; all predictions, apo and holo pooled (hits / predictions). "
              "Both: the two probes of the group pooled.\nDifferences in percentage points.")


SPEC_NOTE = ("Probe groups < 1.5 Å from any ligand interaction position (extended probe groups). Observed: % lying on "
             "an interaction of a type\nthe group represents. Random: same, with the types of the nearby positions "
             "drawn from all interaction positions of that ligand\n(hypergeometric). Enrichment = observed / random. "
             "Boltz sample 0; case–probe pairs common to 1, 3 and 5 copies; apo and holo pooled. "
             f"*: fewer than {MIN_N} groups.")


def specificity_sites_common():
    """Grupos de sonda sobre una interaccion (hotspots_extended/specificity_sites), solo pares caso-sonda
    comunes a 1/3/5 copias (QC, muestra 0, bolsillos clasificados), apo + holo."""
    cfg = yaml.safe_load(open(ROOT / "config" / "apo.yaml"))
    cls = pd.read_csv(ROOT / "config" / cfg["pocket_classification"], usecols=["system", "classification"])
    ok = set(cls[cls.classification.isin(POCKETS)].system)
    out = []
    for s, _ in SETS:
        r = load_qc_runs(s, cfg["qc"])
        r = r[r.case_id.isin(ok)]
        common = set.intersection(*[set(zip(g.case_id, g.probe)) for _, g in r.groupby("conc")])
        r = r[[k in common for k in zip(r.case_id, r.probe)]]
        d = pd.read_csv(ROOT / f"results_{s}" / "hotspots_extended" / "specificity_sites.csv.gz")
        out.append(d[d.run.isin(r.run)].assign(set=s))
    return pd.concat(out, ignore_index=True)


def specificity_common_tables():
    """t30: especificidad quimica por sonda y bolsillo, 1 copia. t31: por sonda y numero de copias.
    Pares comunes, apo + holo, sin z ni p."""
    d = specificity_sites_common()
    order = probe_order()
    labels = ["All probes" if p == "all" else p.capitalize() for p in order]

    def cell(g):
        o, e = 100 * g.correct.mean(), 100 * g.exp.mean()
        return {"Groups (n)": f"{len(g):,}", "Obs / random (%)": f"{o:.0f} / {e:.0f}", "Enrichment": f"{o / e:.2f}×" + ("*" if len(g) < MIN_N else "")}, \
            {"n": len(g), "obs": o, "exp": e, "enrichment": o / e}

    def build(d, key, levels, lab):
        rows, csv = {}, {}
        for probe, plab in zip(order, labels):
            gp = d if probe == "all" else d[d.probe == probe]
            row, crow = {}, {}
            for k in levels:
                gk = gp if k == "all" else gp[gp[key] == k]
                a, b = cell(gk)
                row.update({(lab(k), c): v for c, v in a.items()})
                crow.update({(k, c): v for c, v in b.items()})
            rows[plab], csv[plab] = row, crow
        t = pd.DataFrame(rows).T
        fmt = t.copy()
        fmt.columns = [c[1] for c in t.columns]
        fmt.index.name = "Probe"
        return fmt, pd.DataFrame(csv).T, [(lab(k), 3) for k in levels]

    fmt, csv, groups = build(d[d.conc == 1], "pocket", POCKETS + ["all"], lambda k: "All pockets" if k == "all" else POCKET_LABELS[k])
    save(fmt, "t30_chemical_specificity_pocket", "Chemical specificity of probe placement, by pocket type (1 probe copy)",
         csv=csv, first_col_w=1.9, col_w=[0.95, 1.55, 1.05] * 4, col_groups=groups, note=SPEC_NOTE)
    fmt, csv, groups = build(d, "conc", CONCS, conc_label)
    save(fmt, "t31_chemical_specificity_copies", "Chemical specificity of probe placement, by number of copies",
         csv=csv, first_col_w=1.9, col_w=[0.95, 1.55, 1.05] * 3, col_groups=groups,
         note=SPEC_NOTE.replace(" Boltz", "\nAll pocket types. Boltz"))


RES_DIRS = [("residues", "Pocket shell (\u2264 7 \u00c5)", "\u2264 7 \u00c5"),
            ("residues_shell4.5A", "First shell (\u2264 4.5 \u00c5)", "\u2264 4.5 \u00c5")]
RESOVL_NOTE = ("One row per probe copy placed on the crystal ligand (heavy atom \u2264 2.5 \u00c5), 1 probe copy per run, "
            "Boltz sample 0, apo and holo pooled.\nL: residues making a validated interaction with the crystal ligand. "
            "P: residues of the reference shell with a heavy atom \u2264 4 \u00c5 from the probe.\nPrecision = |P \u2229 L| / |P|; "
            "recall = |P \u2229 L| / |L|. Random: |P| residues drawn from the reference shell (hypergeometric), which is "
            "the\nresidues within 7 \u00c5 of the ligand, or only the first shell within 4.5 \u00c5. Enrichment = observed / "
            "random.")


def residue_copies(d):
    """Copias de sonda sobre el ligando (probe_residues.py), 1 copia, bolsillos clasificados, apo + holo."""
    x = pd.concat([pd.read_csv(ROOT / f"results_{s}" / d / "copy_residues.csv").assign(set=s) for s, _ in SETS])
    return x[(x.conc == 1) & x.on_ligand & x.pocket.isin(POCKETS)]


def _res_stats(g):
    return dict(n=len(g), touch=100 * g.touches_L.mean(), touch_exp=100 * g.exp_touch.mean(),
                prec=100 * g.n_PL.sum() / g.n_P.sum(), prec_exp=100 * g.exp_precision.mean(),
                recall=100 * g.recall.mean())


def residue_overlap_tables():
    """t32: solapamiento sonda-ligando a nivel de residuo, por tipo de bolsillo y por las dos definiciones
    de bolsillo de referencia. t33: lo mismo desglosado por sonda (suplementaria)."""
    data = {d: residue_copies(d) for d, _, _ in RES_DIRS}

    # t32: filas = tipo de bolsillo
    rows, csv = {}, {}
    for pk in POCKETS + ["all"]:
        lab = "All pockets" if pk == "all" else POCKET_LABELS[pk]
        row, crow = {}, {}
        for i, (d, glab, _) in enumerate(RES_DIRS):
            g = data[d]
            g = g if pk == "all" else g[g.pocket == pk]
            c = _res_stats(g)
            if i == 0:
                row["Copies (n)"] = f"{c['n']:,}"
            row[(glab, "Touching L (%)")] = f"{c['touch']:.1f} / {c['touch_exp']:.1f}"
            row[(glab, "Precision (%)")] = f"{c['prec']:.1f} / {c['prec_exp']:.1f}"
            row[(glab, "Enrichment")] = f"{c['prec'] / c['prec_exp']:.2f}\u00d7"
            crow.update({f"{d}_{k}": v for k, v in c.items()})
            crow[f"{d}_enrichment"] = c["prec"] / c["prec_exp"]
        row["Recall (%)"] = f"{_res_stats(data[RES_DIRS[0][0]] if pk == 'all' else data[RES_DIRS[0][0]][data[RES_DIRS[0][0]].pocket == pk])['recall']:.1f}"
        rows[lab], csv[lab] = row, crow
    show = pd.DataFrame(rows).T
    show.columns = [c if isinstance(c, str) else c[1] for c in show.columns]
    show.index.name = "Pocket type"
    save(show, "t32_residue_overlap_pocket",
         "Protein residues contacted by the probe vs residues used by the crystal ligand",
         csv=pd.DataFrame(csv).T, first_col_w=1.6, col_w=[1.0, 1.5, 1.45, 1.1, 1.5, 1.45, 1.1, 1.05],
         col_groups=[("", 1)] + [(g, 3) for _, g, _ in RES_DIRS] + [("", 1)], note=RESOVL_NOTE)

    # t33: filas = sonda, columnas = enriquecimiento por bolsillo y por definicion
    order, labels = probe_order(), None
    labels = ["All probes" if p == "all" else p.capitalize() for p in order]
    rows, csv = {}, {}
    for probe, plab in zip(order, labels):
        row, crow = {}, {}
        for i, (d, _, short) in enumerate(RES_DIRS):
            g = data[d]
            g = g if probe == "all" else g[g.probe == probe]
            if i == 0:
                row["Copies (n)"] = f"{len(g):,}"
            for pk in POCKETS + ["all"]:
                gg = g if pk == "all" else g[g.pocket == pk]
                c = _res_stats(gg)
                e = c["prec"] / c["prec_exp"]
                head = "All" if pk == "all" else POCKET_LABELS[pk]
                row[(short, head)] = f"{e:.2f}\u00d7" + ("*" if c["n"] < MIN_N else "")
                crow[f"{d}_{pk}_enrichment"] = e
                crow[f"{d}_{pk}_n"] = c["n"]
        rows[plab], csv[plab] = row, crow
    show = pd.DataFrame(rows).T
    show.columns = [c if isinstance(c, str) else c[1] for c in show.columns]
    show.index.name = "Probe"
    save(show, "t33_residue_overlap_by_probe",
         "Residue-level enrichment by probe and pocket type",
         csv=pd.DataFrame(csv).T, first_col_w=1.9, col_w=[1.0] + [1.0] * 8,
         col_groups=[("", 1)] + [(f"Enrichment, {g[0].lower() + g[1:]}", 4) for _, g, _ in RES_DIRS],
         note=RESOVL_NOTE + f" *: fewer than {MIN_N} copies.")


def model_tables():
    """t21 / t22: variacion entre las 5 muestras de Boltz (model_variability.py), 1 copia."""
    pk = POCKETS + ["all"]
    cols = [(s, p) for s, _ in SETS for p in pk]
    groups = [(lab, len(pk)) for _, lab in SETS]
    mdir = {s: ROOT / f"results_{s}" / "models" for s, _ in SETS}
    pos = {s: pd.read_csv(mdir[s] / "position_x1.csv") for s, _ in SETS}

    def sel(d, p):
        return d if p == "all" else d[d.pocket == p]

    # t21: acierto por muestra
    rows = {}
    for m in range(5):
        rows[f"Sample {m}" + (" (top confidence)" if m == 0 else "")] = {
            (s, p): pick(pd.read_csv(mdir[s] / "hit_by_model.csv"), conc=1, model=m, pocket=p).pct_hit.iloc[0]
            for s, p in cols}
    rows["Any of the 5 samples"] = {(s, p): 100 * (sel(pos[s], p).n_models_hit > 0).mean() for s, p in cols}
    rows["Consensus sample"] = {(s, p): 100 * sel(pos[s], p).hit_consensus.mean() for s, p in cols}
    t = pd.DataFrame(rows).T[cols]
    fmt = t.map(pct).astype(object)
    fmt.columns = [POCKET_LABELS[p] for _, p in cols]
    fmt.index.name = "Boltz-2 sample"
    n = {(s, p): len(sel(pos[s], p)) for s, p in cols}
    save(fmt, "t21_hit_by_sample", "Hit rate (%) of each Boltz-2 sample, by pocket type (1 probe copy)",
         csv=t, first_col_w=2.6, col_w=0.85, col_groups=groups,
         note=COMMON_NOTE + "\nSamples ranked by Boltz-2 confidence score (sample 0 = highest). Runs with all 5 samples "
              "passing quality control: " + ", ".join(f"{s} {n[(s, 'all')]}" for s, _ in SETS) + ".\n"
              "Consensus: sample 0 if it is in the largest group of samples with probe centroids < 2 Å apart, "
              "otherwise a sample of that group.")

    # t22: acuerdo entre muestras
    bins = [("5", [5]), ("3–4", [3, 4]), ("1–2", [1, 2])]
    rows = {}
    for p in pk:
        row = {}
        for s, _ in SETS:
            g = sel(pos[s], p)
            row[(s, "All 5 agree (% runs)")] = f"{100 * (g.group_size == 5).mean():.0f}"
            for lab, sizes in bins:
                gg = g[g.group_size.isin(sizes)]
                row[(s, f"Hit, {lab} agree")] = pct(100 * gg.hit_m0.mean()) if len(gg) else "–"
            row[(s, "Spread (Å)")] = f"{g.spread.median():.1f}"
        rows[POCKET_LABELS[p]] = row
    t = pd.DataFrame(rows).T
    fmt = t.copy()
    fmt.columns = [c[1] for c in t.columns]
    fmt.index.name = "Pocket type"
    save(fmt, "t22_sample_agreement", "Agreement between the 5 Boltz-2 samples and hit rate (1 probe copy)",
         csv=t, first_col_w=1.5, col_w=[1.85, 1.15, 1.25, 1.25, 1.05] * 2,
         col_groups=[("Apo sequence", 5), ("Holo sequence", 5)],
         note="Agreement: size of the largest group of samples whose probe centroids are all < 2 Å apart (crystal frame). "
              "Hit: sample 0 within 2.5 Å\nof the crystal ligand, among runs with that agreement. Spread: median "
              "distance of the 5 probe centroids to their medoid (median over runs).")


def redundancy_table():
    """t20: parecido al holo y aciertos segun cuantas veces esta la proteina en el PDB (pdb_redundancy.py)."""
    counts = [("n_with_lig", "Same ligand"), ("n_total", "All entries")]
    rows = {}
    for col, lab in counts:
        for b in ["1", "2–5", "6–20", ">20"] if col == "n_with_lig" else ["≤5", "6–20", "21–100", ">100"]:
            row = {}
            for s, _ in SETS:
                mem = ROOT / f"results_{s}" / "memorization"
                c = pick(pd.read_csv(mem / "conformation_by_redundancy.csv", dtype={"bin": str}),
                         count=col, pocket="all", bin=b).iloc[0]
                h = pick(pd.read_csv(mem / "hits_by_redundancy.csv", dtype={"bin": str}), count=col, conc=1,
                         bin=b).iloc[0]
                row.update({(s, "Cases (n)"): f"{c.n_cases:.0f}", (s, "Closer to holo (%)"): pct(c.pct_closer_holo),
                            (s, "Cases, 1 copy (n)"): f"{h.n_cases:.0f}", (s, "Hit rate (%)"): pct(h.pct_hit)})
            rows[f"{lab}: {b}"] = row
    t = pd.DataFrame(rows).T
    fmt = t.copy()
    fmt.columns = [c[1] for c in t.columns]
    fmt.index.name = "PDB entries of the protein"
    rho = {s: pd.read_csv(ROOT / f"results_{s}" / "memorization" / "correlations.csv").set_index(
        ["count", "pocket", "outcome"]).spearman for s, _ in SETS}
    key = ("pocket", "all", "delta_pocket_heavy (closer to holo)")
    rtxt = "; ".join(f"{s}: same ligand {rho[s][('n_with_lig',) + key[1:]]:.2f}, all entries "
                     f"{rho[s][('n_total',) + key[1:]]:.2f}" for s, _ in SETS)
    save(fmt, "t20_pdb_redundancy", "Holo-likeness and hit rate vs. PDB entries of the protein before the Boltz-2 cutoff",
         csv=t, first_col_w=2.6, col_w=[0.95, 1.6, 1.55, 1.15] * 2,
         col_groups=[("Apo sequence", 4), ("Holo sequence", 4)],
         note="PDB entries released before 2023-06-01 (Boltz-2 training cutoff) of the holo protein (UniProt); "
              "same ligand: entries with the case ligand,\nincluding the holo crystal itself. Closer to holo: % of "
              f"predictions with lower pocket heavy-atom RMSD to holo (cases with apo–holo pocket Cα ≥ {MIN_XTAL_DIFF:g} Å).\n"
              f"Hit rate: probe ≤ {CUT:g} Å from the ligand, 1 copy. Boltz sample 0. Spearman ρ (log entries vs. "
              f"holo-likeness, per case) — {rtxt}.")


DEFS = [("hotspots", "reference"), ("hotspots_extended", "extended")]
MIN_POS = 20   # %TI con menos posiciones del cristal se muestra como "–" (como MIN_REAL del paso 7)
TI_NOTE = ("%TI: crystal interaction positions with a probe group of the matching type < 1.5 Å away, over the positions "
           "the probe copies\ncould cover. %PS: % of probe groups lying on an interaction of their type. "
           "Boltz sample 0.")


def ti_ps(s, d, conc):
    return pd.read_csv(ROOT / f"results_{s}" / d / f"x{conc}" / "probe_ti_ps.csv")


def spec(s, d):
    return pd.read_csv(ROOT / f"results_{s}" / d / "specificity_summary.csv")


def hotspot_tables():
    order = probe_order()
    labels = ["All probes" if p == "all" else p.capitalize() for p in order]

    # t17: %TI / %PS por sonda, 1 copia, ambas definiciones
    blocks = [(s, d, dl) for s, _ in SETS for d, dl in DEFS]
    rows = {}
    for probe, lab in zip(order, labels):
        row = {}
        for s, d, dl in blocks:
            r = pick(ti_ps(s, d, 1), probe=probe, pocket="all").iloc[0]
            row[(s, dl, "%TI")] = "–" if r.n_pos < MIN_POS else f"{r.pct_TI:.1f}"
            row[(s, dl, "%PS")] = f"{r.pct_PS:.1f}"
            row[(s, dl, "n_pos")] = r.n_pos
        rows[lab] = row
    t = pd.DataFrame(rows).T
    shown = [c for c in t.columns if c[2] != "n_pos"]
    fmt = t[shown].copy()
    fmt.columns = [c[2] for c in shown]
    fmt.index.name = "Probe"
    save(fmt, "t17_ti_ps_by_probe", "Crystal interactions reproduced by the probes (%TI / %PS, 1 probe copy)",
         csv=t, first_col_w=1.9, col_w=0.8,
         col_groups=[(f"{s.capitalize()} seq., {dl}", 2) for s, d, dl in blocks],
         note=TI_NOTE + f" – : fewer than {MIN_POS} crystal positions.\nReference: probe groups of the reference "
              "table. Extended: adds the nitrile N (acceptor), the carboxylate O\n(acceptors) and CH₃ of acetate, and "
              "NH₃⁺ as H-bond donor.")

    # t18: especificidad quimica por sonda, 1 copia, definicion extendida
    rows = {}
    for probe, lab in zip(order, labels):
        row = {}
        for s, _ in SETS:
            r = pick(spec(s, "hotspots_extended"), conc=1, probe=probe, group="all", pocket="all").iloc[0]
            row.update({(s, "Groups (n)"): f"{r.n_sites:,.0f}",
                        (s, "Correct type (obs / rand)"): f"{r.correct_obs:.0f} / {r.correct_exp:.0f}",
                        (s, "Enrichment"): f"{r.enrichment:.2f}×", (s, "z"): f"{r.z:.1f}"})
        rows[lab] = row
    t = pd.DataFrame(rows).T
    fmt = t.copy()
    fmt.columns = [c[1] for c in t.columns]
    fmt.index.name = "Probe"
    save(fmt, "t18_chemical_specificity",
         "When a probe group lies on a ligand interaction, is it the right type? (1 probe copy)",
         csv=t, first_col_w=1.9, col_w=[0.95, 2.0, 1.05, 0.6] * 2,
         col_groups=[("Apo sequence", 4), ("Holo sequence", 4)],
         note="Probe groups < 1.5 Å from any ligand interaction position. Correct type: the position is of a type the "
              "group represents.\nRandom: types of the nearby positions drawn from all interaction positions of that "
              "ligand (hypergeometric). Extended probe groups; Boltz sample 0.")

    # t19: %TI y especificidad por bolsillo y copias, definicion extendida
    cols, groups = set_conc_cols()
    rows = {}
    for p in POCKETS + ["all"]:
        rows[f"{POCKET_LABELS[p]}, %TI"] = {(s, c): pick(ti_ps(s, "hotspots_extended", c), probe="all",
                                                         pocket=p).pct_TI.iloc[0] for s, c in cols}
    for p in POCKETS + ["all"]:
        rows[f"{POCKET_LABELS[p]}, specificity"] = {
            (s, c): pick(spec(s, "hotspots_extended"), conc=c, probe="all", group="all", pocket=p).enrichment.iloc[0]
            for s, c in cols}
    t = pd.DataFrame(rows).T[cols]
    fmt = pd.DataFrame({k: [f"{v:.2f}×" if "specificity" in i else f"{v:.1f}" for i, v in t[k].items()]
                        for k in cols}, index=t.index)
    fmt.columns = [conc_label(c) for _, c in cols]
    fmt.index.name = "Pocket type"
    save(fmt, "t19_ti_by_pocket", "Reproduced interactions (%TI) and chemical specificity, by pocket and copies",
         csv=t, first_col_w=2.3, col_w=0.95, col_groups=groups, group_rules=False,
         note=TI_NOTE + "\nSpecificity: observed / random % of probe groups on an interaction of their own type "
                        "(see t18). Extended probe groups.")


REFS = [("residues", "Pocket (≤ 7 Å)"), ("residues_shell4.5A", "First shell (≤ 4.5 Å)")]
RES_NOTE = ("Probe copies touching the pocket (heavy atom ≤ 4 Å of a residue), Boltz sample 0. Interacting residues: "
            "validated ligand interactions\n(Interactions-search). Random: same number of residues drawn from the "
            "reference set (hypergeometric). Precision: % of touched residues that interact.")


def ti_ps_pooled_table():
    """t17b: %TI / %PS por sonda y tipo de bolsillo, 1 copia, definicion extendida, apo + holo juntos
    (conteos sumados: encontradas / capacidad y grupos correctos / grupos, no promedio de %)."""
    order = probe_order()
    d = pd.concat([ti_ps(s, "hotspots_extended", 1) for s, _ in SETS])
    g = d.groupby(["probe", "pocket"])[["n_found_eff", "capacity", "n_pos", "n_sites_correct", "n_sites"]].sum()
    g["TI"] = 100 * g.n_found_eff / g.capacity
    g["PS"] = 100 * g.n_sites_correct / g.n_sites
    pk = POCKETS + ["all"]
    rows = {}
    for probe in order:
        lab = "All probes" if probe == "all" else probe.capitalize()
        rows[lab] = {}
        for p in pk:
            r = g.loc[(probe, p)]
            rows[lab][(p, "%TI")] = "–" if r.n_pos < MIN_POS else f"{r.TI:.1f}"
            rows[lab][(p, "%PS")] = f"{r.PS:.1f}"
    fmt = pd.DataFrame(rows).T
    csv = g.reset_index()
    csv["probe"] = pd.Categorical(csv.probe, order)
    csv["pocket"] = pd.Categorical(csv.pocket, pk)
    shown = fmt.copy()
    shown.columns = [c[1] for c in fmt.columns]
    shown.index.name = "Probe"
    save(shown, "t17b_ti_ps_by_pocket_pooled",
         "Crystal interactions reproduced by the probes (%TI / %PS), by pocket type",
         csv=csv.sort_values(["probe", "pocket"]).set_index(["probe", "pocket"]).round(1),
         first_col_w=1.9, col_w=0.8, col_groups=[(POCKET_LABELS[p], 2) for p in pk],
         note=TI_NOTE.replace("Boltz sample 0.", "Boltz sample 0; 1 probe copy.") + f" – : fewer than {MIN_POS} crystal "
              "positions.\nExtended probe groups: adds the nitrile N (acceptor), the carboxylate O (acceptors) and "
              "CH₃ of acetate,\nand NH₃⁺ as H-bond donor. Apo and holo predictions pooled (counts summed).")


def interaction_case_scores():
    """Por (set, caso, sonda, copias): fraccion de copias de la sonda (muestra 0) con al menos un grupo sobre una
    interaccion real de su tipo (definicion extendida). Solo pares cuyo cristal tiene posiciones de esos tipos."""
    rows = []
    for s, _ in SETS:
        for c in CONCS:
            b = ROOT / f"results_{s}" / "hotspots_extended" / f"x{c}"
            m = pd.read_csv(b / "matches_sites.csv.gz")
            m = m[m.model == 0]
            cp = m.groupby(["case_id", "probe", "pocket", "run", "probe_chain"]).correct.any().reset_index()
            tp = pd.read_csv(b / "ti_pairs.csv")
            cp = cp.merge(tp.loc[tp.n_pos > 0, ["case_id", "probe"]], on=["case_id", "probe"])
            case = cp.groupby(["case_id", "probe", "pocket"]).correct.mean().rename("score").reset_index()
            rows.append(case.assign(set=s, conc=c))
    return pd.concat(rows)


def interaction_case_table():
    """t17c: % por caso de copias que recuperan >= 1 interaccion del cristal (1 copia: si/no; 3 o 5: fraccion),
    promedio sobre casos, apo + holo juntos, por sonda x bolsillo x copias."""
    d = interaction_case_scores()
    order = probe_order()
    pk = POCKETS + ["all"]
    rows, ns = {}, {}
    for probe in order:
        lab = "All probes" if probe == "all" else probe.capitalize()
        rows[lab], ns[lab] = {}, {}
        for p in pk:
            for c in CONCS:
                g = d[(d.conc == c) & ((d.probe == probe) | (probe == "all")) & ((d.pocket == p) | (p == "all"))]
                rows[lab][(p, c)] = 100 * g.score.mean()
                ns[lab][(p, c)] = len(g)
    t, n = pd.DataFrame(rows).T, pd.DataFrame(ns).T
    fmt = t.map(pct).astype(object)
    fmt.columns = [conc_label(c).replace(" copies", "").replace(" copy", "") + "×" for _, c in t.columns]
    fmt.index.name = "Probe"
    save(fmt, "t17c_interaction_cases_pooled",
         "Cases where the probe reproduces a crystal interaction (%), by pocket type and copies",
         csv=t.join(n, rsuffix="_n"), first_col_w=1.9, col_w=0.62,
         col_groups=[(POCKET_LABELS[p], len(CONCS)) for p in pk],
         note="A probe copy is correct if at least one of its groups lies < 1.5 Å from a crystal interaction position "
              "of a matching type\n(extended probe groups). Per case: fraction of correct copies (1 copy: 0 or 100 %; "
              "2 of 3 copies: 67 %); table: mean over cases.\nOnly case–probe pairs whose crystal ligand makes at "
              "least one interaction of the probe's types. 1×/3×/5×: probe copies per run.\n"
              "Boltz sample 0; apo and holo predictions pooled.")


def res_summary(s, ref):
    d = pd.read_csv(ROOT / f"results_{s}" / ref / "residue_summary.csv", dtype={"on_ligand": str})
    d["conc"] = d.conc.astype(int)
    return d


def residue_tables(cls):
    # t14: resumen 1 copia
    rows = {}
    for ref, ref_lab in REFS:
        for loc, loc_lab in (("True", "on ligand"), ("False", "in pocket, off ligand")):
            row = {}
            for s, _ in SETS:
                r = pick(res_summary(s, ref), conc=1, probe="all", pocket="all", on_ligand=loc).iloc[0]
                row.update({(s, "Copies (n)"): f"{r.n_copies:,.0f}",
                            (s, "Touch (obs / rand)"): f"{r.touch_obs:.0f} / {r.touch_exp:.0f}",
                            (s, "Precision (obs / rand)"): f"{r.precision_obs:.0f} / {r.precision_exp:.0f}",
                            (s, "Enrichment"): f"{r.enrichment:.2f}×"})
            rows[f"{ref_lab}, {loc_lab}"] = row
    t = pd.DataFrame(rows).T
    fmt = t.copy()
    fmt.columns = [c[1] for c in t.columns]
    fmt.index.name = "Reference, copy location"
    save(fmt, "t14_residue_contacts", "Does the probe touch the residues that interact with the ligand? (1 probe copy)",
         csv=t, first_col_w=3.5, col_w=[0.95, 1.45, 1.75, 1.05] * 2,
         col_groups=[("Apo sequence", 4), ("Holo sequence", 4)],
         note=RES_NOTE + f"\nTouch: % of copies touching ≥ 1 interacting residue. On ligand: ≤ {CUT:g} Å from the crystal ligand.")

    # t15: por sonda, copias sobre el ligando, 1 copia
    order = probe_order()
    rows = {}
    for probe in order:
        row = {}
        for s, _ in SETS:
            r7 = pick(res_summary(s, REFS[0][0]), conc=1, probe=probe, pocket="all", on_ligand="True").iloc[0]
            r4 = pick(res_summary(s, REFS[1][0]), conc=1, probe=probe, pocket="all", on_ligand="True").iloc[0]
            row.update({(s, "Copies (n)"): f"{r7.n_copies:,.0f}", (s, "Enr. ≤ 7 Å"): f"{r7.enrichment:.2f}×",
                        (s, "Enr. ≤ 4.5 Å"): f"{r4.enrichment:.2f}×", (s, "z (≤ 4.5 Å)"): f"{r4.touch_z:.1f}",
                        (s, "Recall (%)"): f"{r7.recall:.0f}"})
        rows["All probes" if probe == "all" else probe.capitalize()] = row
    t = pd.DataFrame(rows).T
    fmt = t.copy()
    fmt.columns = [c[1] for c in t.columns]
    fmt.index.name = "Probe"
    save(fmt, "t15_residue_enrichment_by_probe",
         "Enrichment of interacting residues among those touched by the probe, by probe (1 copy, on ligand)",
         csv=t, first_col_w=1.9, col_w=[0.95, 1.05, 1.2, 1.1, 1.05] * 2,
         col_groups=[("Apo sequence", 5), ("Holo sequence", 5)],
         note=RES_NOTE + f"\nCopies ≤ {CUT:g} Å from the ligand. Enr.: observed / random precision, against the whole pocket "
                         "(≤ 7 Å) or the first shell (≤ 4.5 Å).\nz: observed vs random number of copies touching an "
                         "interacting residue (first shell). Recall: % of interacting residues touched by the copy.")

    # t16: enriquecimiento (primera capa) por bolsillo y copias, copias sobre el ligando
    cols, groups = set_conc_cols()
    rows = {}
    for p in POCKETS + ["all"]:
        rows[POCKET_LABELS[p]] = {(s, c): pick(res_summary(s, REFS[1][0]), conc=c, probe="all", pocket=p,
                                                on_ligand="True").enrichment.iloc[0] for s, c in cols}
    t = pd.DataFrame(rows).T[cols]
    off = {(s, c): pick(res_summary(s, REFS[1][0]), conc=c, probe="all", pocket="all",
                        on_ligand="False").enrichment.iloc[0] for s, c in cols}
    fmt = t.map(lambda v: f"{v:.2f}×").astype(object)
    fmt.loc["All, off ligand"] = [f"{off[k]:.2f}×" for k in cols]
    fmt.columns = [conc_label(c) for _, c in cols]
    fmt.index.name = "Pocket type"
    save(fmt, "t16_residue_enrichment_by_pocket",
         "Interacting-residue enrichment (first shell), by pocket and copies",
         csv=t, first_col_w=2.0, col_w=0.95, col_groups=groups, group_rules=False,
         note="Observed / random % of touched residues that interact with the ligand; random = same number of "
              "residues\nfrom the first shell (≤ 4.5 Å of the ligand). Boltz sample 0. 1.00× = random.\n"
              f"Copies ≤ {CUT:g} Å from the ligand; last row: copies in the pocket but > {CUT:g} Å from it.")


if __name__ == "__main__":
    main()

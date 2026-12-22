#!/usr/bin/env python3
"""Tablas PNG (+ CSV) de Runs N' Poses, equivalentes a summary_tables.py + probe_pairs.py de Set_Replicas.

En vez de apo/holo x 1/3/5 copias x rigid/flexible/cryptic: solo secuencia holo, 1 copia, y los casos se
separan por similitud con el entrenamiento de Boltz-2 (config/rnp_similarity_classes.csv, ver
scripts/rnp_similarity_classes.py). Lee lo que dejaron en results_rnp/ los pasos de scripts/rerun_rnp.sh.
Mismos numeros de tabla que en results_paper/summary/ (las que no aplican se saltean).

Salidas (results_rnp/summary/):
  t01_dataset                    predicciones, casos, sistemas y PDB por grupo de similitud
  t02_hit_rate_overview          % acierto, todas las sondas (muestra 0 / cualquiera de 5 / 5 juntas)
  t03_hit_rate_by_probe          % acierto por sonda y grupo (fondo verde)
  t05_cutoff_2.5_vs_3            % acierto con 2.5 y 3 A
  t14_residue_contacts           la sonda toca residuos que interactuan con el ligando?
  t15_residue_enrichment_by_probe  enriquecimiento de residuos que interactuan, por sonda
  t16_residue_enrichment_by_group  idem por grupo de similitud
  t17_ti_ps_by_probe             %TI / %PS por sonda (definicion de referencia y extendida)
  t17b_ti_ps_by_group            %TI / %PS por sonda y grupo (extendida)
  t18_chemical_specificity       tipo correcto de interaccion vs azar, por sonda
  t19_ti_by_group                %TI y especificidad por grupo
  t21_hit_by_sample              % acierto de cada muestra de Boltz, por grupo
  t22_sample_agreement           acuerdo entre las 5 muestras y acierto
  t23_probe_pairs(_matrix)       pares de sondas
  t24_probe_triples              trios de sondas
  t25_best_k_probes              mejor combinacion de k sondas

Uso: python scripts/summary_rnp.py [--config config/rnp.yaml]
"""
import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_hex

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from silc_boltz.config import load_config  # noqa: E402
from silc_boltz.tables import draw_table  # noqa: E402

CUT = 2.5
MIN_N = 20     # celdas con menos predicciones se marcan con *
MIN_POS = 20   # %TI con menos posiciones del cristal se muestra como "–"
GREEN_PASTEL = ["#f4faf3", "#d6efd2", "#b4e0ac", "#8ecd85", "#6db865"]   # igual que summary_tables.py
GROUPS = ["train", "sim00_40", "sim40_70", "sim70_90", "sim90_100"]
GK = GROUPS + ["all"]
GLAB = {"train": "In training", "sim00_40": "Sim <40", "sim40_70": "Sim 40–70", "sim70_90": "Sim 70–90",
        "sim90_100": "Sim ≥90", "all": "All"}
COMMON_NOTE = (f"Hit: probe heavy atom ≤ {CUT:g} Å from a crystal-ligand heavy atom (Cα superposition on the holo "
               "crystal).\nRuns N' Poses, holo sequence, 1 probe copy.")
GROUP_NOTE = ("In training: released before 2023-06-01 (Boltz-2 training cutoff). Sim: SuCOS-shape × pocket coverage "
              "to the most similar\nPDB system before that date (Škrinjar et al. 2025), for complexes released after it.")
TI_NOTE = ("%TI: crystal interaction positions with a probe group of the matching type < 1.5 Å away, over the positions "
           "the probe copies\ncould cover. %PS: % of probe groups lying on an interaction of their type. "
           "Boltz sample 0.")
RES_NOTE = ("Probe copies touching the pocket (heavy atom ≤ 4 Å of a residue), Boltz sample 0. Interacting residues: "
            "validated ligand interactions\n(Interactions-search). Random: same number of residues drawn from the "
            "reference set (hypergeometric). Precision: % of touched residues that interact.")

RES = OUT = None
CMAP = LinearSegmentedColormap.from_list("green_pastel", GREEN_PASTEL)


def save(df, name, title, note, csv=None, **kw):
    (csv if csv is not None else df).to_csv(OUT / f"{name}.csv")
    draw_table(df, title, OUT / f"{name}.png", note=note, bold_last_col=False, **kw)
    print(f"{name}.png")


def pct(v):
    return "–" if pd.isna(v) else f"{v:.1f}"


def pick(d, **kw):
    for k, v in kw.items():
        d = d[d[k] == v]
    return d


def plab(p):
    return "All probes" if p == "all" else p.capitalize()


def shader(vals):
    lo, hi = np.floor(np.nanmin(vals) / 5) * 5, np.ceil(np.nanmax(vals) / 5) * 5
    return (lambda x: to_hex(CMAP((x - lo) / (hi - lo))) if pd.notna(x) else None), lo, hi


def sweep(cut=CUT):
    return pd.read_csv(RES / "sweep" / f"sweep_{cut:g}A_long.csv")


def probe_order():
    d = pick(sweep(), subset="all", level="prediction", samples="model_0", pocket="all").set_index("probe")
    return d.pct_hit.drop("all").sort_values(ascending=False).index.tolist() + ["all"]


def ncases():
    d = pick(sweep(), subset="all", level="prediction", samples="model_0", probe="all").set_index("pocket")
    return d.n_cases


def cases_note():
    n = ncases()
    return "Cases: " + ", ".join(f"{GLAB[g].lower()} {n[g]}" for g in GK) + "."


def classes(cfg):
    c = pd.read_csv(cfg["pocket_classification"]).rename(columns={"system": "case_id", "classification": "pocket"})
    return c[c.pocket.isin(GROUPS)]


def load_runs(cfg):
    """probe_runs con QC del config (como load_qc_runs / probe_pairs.load), todas las muestras."""
    qc = cfg["qc"]
    r = pd.read_csv(RES / "probe_runs.csv", low_memory=False)
    st = pd.read_csv(RES / "reference_sites.csv")
    good = set(st.loc[st.lig_match.isin(qc["lig_match_ok"]), "case_id"])
    r = r[r.status.eq("ok") & r.case_id.isin(good) & (r.align_rmsd <= qc["max_align_rmsd"])
          & (r.seq_identity >= qc["min_seq_identity"])].copy()
    r = r.merge(classes(cfg)[["case_id", "pocket"]], on="case_id")
    r["hit"] = r.best_min_dist <= CUT
    return r


# ---------------------------------------------------------------- t01, t02, t03, t05
def hit_tables(cfg):
    cls = classes(cfg)
    idx = pd.read_csv(RES / "index.csv", usecols=["case_id", "model", "probe", "holo"])
    idx = idx[idx.model == 0].merge(cls, on="case_id")
    runs0 = load_runs(cfg).query("model == 0")
    rows = {}
    for g in GK:
        i = idx if g == "all" else idx[idx.pocket == g]
        c = cls if g == "all" else cls[cls.pocket == g]
        r = runs0 if g == "all" else runs0[runs0.pocket == g]
        rows[g] = {"Predictions (n)": len(i), "Predictions after QC (n)": len(r), "Cases (n)": i.case_id.nunique(),
                   "Systems / PDB entries (n)": c.system_id.nunique(),
                   "Distinct ligands (CCD, n)": c.ligand_ccd_code.nunique(),
                   "Probes per case (mean)": len(i) / i.case_id.nunique(),
                   "Similarity, median": np.nan if g == "train" else
                   c.loc[c.pocket != "train", "sucos_shape_pocket_qcov_2023"].median()}
    t = pd.DataFrame(rows)[GK]
    fmt = t.apply(lambda r: r.map(lambda v: "–" if pd.isna(v) else (f"{v:.1f}" if ("mean" in r.name or "median"
                                  in r.name) else f"{v:,.0f}")), axis=1).astype(object)
    fmt.columns = [GLAB[g] for g in GK]
    fmt.index.name = "Runs N' Poses"
    save(fmt, "t01_dataset", "Runs N' Poses: Boltz-2 predictions by similarity to the training set", csv=t,
         note="One prediction = one Boltz run (case, probe; sample 0 of 5). Case: system + ligand. QC: ligand found "
              "in the crystal, Cα RMSD ≤ 2 Å,\nsequence identity ≥ 0.9. Similarity median: sucos_shape_pocket_qcov_2023 "
              "(0–100),\npost-cutoff cases only. " + GROUP_NOTE,
         first_col_w=2.7, col_w=1.0)

    # t02
    spec = [("prediction", "model_0", "Sample 0"), ("prediction", "any_of_5", "Any of 5 samples"),
            ("prediction", "all_5", "5 samples pooled")]
    s = sweep()
    t = pd.DataFrame({lab: pick(s, subset="all", level=lv, samples=sm, probe="all").set_index("pocket").pct_hit
                      for lv, sm, lab in spec}).T[GK]
    fmt = t.map(pct).astype(object)
    fmt.columns = [GLAB[g] for g in GK]
    fmt.index.name = "Hit rate (%)"
    save(fmt, "t02_hit_rate_overview", "Probe on the crystal ligand: hit rate (%), all probes", csv=t,
         note=COMMON_NOTE + "\nAny of 5: at least one of the 5 Boltz samples hits. Pooled: the 5 samples counted "
              "as separate predictions.\n" + cases_note() + "\n" + GROUP_NOTE,
         first_col_w=2.3, col_w=1.0)

    # t03 (heatmap)
    order = probe_order()
    d = pick(s, subset="all", level="prediction", samples="model_0")
    v = d.pivot(index="probe", columns="pocket", values="pct_hit").reindex(order)[GK]
    n = d.pivot(index="probe", columns="pocket", values="n").reindex(order)[GK]
    shade, lo, hi = shader(v.values)
    fmt = v.map(pct).astype(object).where(n >= MIN_N, v.map(pct) + "*")
    colors = v.map(shade)
    fmt.index = colors.index = [plab(p) for p in order]
    fmt.columns = colors.columns = [GLAB[g] for g in GK]
    fmt.index.name = "Probe"
    save(fmt, "t03_hit_rate_by_probe", "Hit rate per prediction (%), by probe and similarity to the training set",
         csv=v.join(n, rsuffix="_n"), first_col_w=1.9, col_w=1.0, cell_colors=colors,
         note=COMMON_NOTE + "\nBoltz sample 0. " + cases_note() + f" * fewer than {MIN_N} predictions.\n"
              + GROUP_NOTE + f"\nShading: {lo:.0f} % (lightest) to {hi:.0f} % (darkest).")

    # t05
    rows = {f"≤ {c:g} Å": pick(sweep(c), subset="all", level="prediction", samples="model_0", probe="all")
            .set_index("pocket").pct_hit for c in (2.5, 3.0)}
    t = pd.DataFrame(rows).T[GK]
    fmt = t.map(pct).astype(object)
    fmt.columns = [GLAB[g] for g in GK]
    fmt.index.name = "Hit rate (%)"
    save(fmt, "t05_cutoff_2.5_vs_3", "Hit rate (%) with a 2.5 Å and a 3 Å cutoff", csv=t,
         note="Minimum heavy-atom distance probe–crystal ligand. Boltz sample 0; all probes pooled; 1 probe copy.",
         first_col_w=1.6, col_w=1.0)


# ---------------------------------------------------------------- t14, t15, t16
REFS = [("residues", "Pocket (≤ 7 Å)"), ("residues_shell4.5A", "First shell (≤ 4.5 Å)")]


def res_summary(ref):
    return pd.read_csv(RES / ref / "residue_summary.csv", dtype={"on_ligand": str})


def residue_tables():
    rows = {}
    for ref, ref_lab in REFS:
        for loc, loc_lab in (("True", "on ligand"), ("False", "in pocket, off ligand")):
            r = pick(res_summary(ref), probe="all", pocket="all", on_ligand=loc).iloc[0]
            rows[f"{ref_lab}, {loc_lab}"] = {
                "Copies (n)": f"{r.n_copies:,.0f}", "Touch (obs / rand)": f"{r.touch_obs:.0f} / {r.touch_exp:.0f}",
                "Precision (obs / rand)": f"{r.precision_obs:.0f} / {r.precision_exp:.0f}",
                "Enrichment": f"{r.enrichment:.2f}×", "z (touch)": f"{r.touch_z:.1f}"}
    fmt = pd.DataFrame(rows).T
    fmt.index.name = "Reference, copy location"
    save(fmt, "t14_residue_contacts", "Does the probe touch the residues that interact with the ligand?",
         csv=fmt, first_col_w=3.5, col_w=[0.95, 1.45, 1.75, 1.05, 0.9],
         note=RES_NOTE + f"\nTouch: % of copies touching ≥ 1 interacting residue. On ligand: ≤ {CUT:g} Å from the "
                         "crystal ligand. All similarity groups.")

    order = probe_order()
    rows = {}
    for probe in order:
        r7 = pick(res_summary(REFS[0][0]), probe=probe, pocket="all", on_ligand="True").iloc[0]
        r4 = pick(res_summary(REFS[1][0]), probe=probe, pocket="all", on_ligand="True").iloc[0]
        rows[plab(probe)] = {"Copies (n)": f"{r7.n_copies:,.0f}", "Enr. ≤ 7 Å": f"{r7.enrichment:.2f}×",
                             "Enr. ≤ 4.5 Å": f"{r4.enrichment:.2f}×", "z (≤ 4.5 Å)": f"{r4.touch_z:.1f}",
                             "Recall (%)": f"{r7.recall:.0f}"}
    fmt = pd.DataFrame(rows).T
    fmt.index.name = "Probe"
    save(fmt, "t15_residue_enrichment_by_probe",
         "Enrichment of interacting residues among those touched by the probe, by probe (on ligand)",
         csv=fmt, first_col_w=1.9, col_w=[0.95, 1.05, 1.2, 1.1, 1.05],
         note=RES_NOTE + f"\nCopies ≤ {CUT:g} Å from the ligand. Enr.: observed / random precision, against the whole "
                         "pocket (≤ 7 Å) or the first shell (≤ 4.5 Å).\nz: observed vs random number of copies "
                         "touching an interacting residue (first shell). Recall: % of interacting residues touched.")

    rows = {}
    for g in GK:
        r7 = pick(res_summary(REFS[0][0]), probe="all", pocket=g, on_ligand="True").iloc[0]
        r4 = pick(res_summary(REFS[1][0]), probe="all", pocket=g, on_ligand="True").iloc[0]
        off = pick(res_summary(REFS[1][0]), probe="all", pocket=g, on_ligand="False").iloc[0]
        rows[GLAB[g]] = {"Copies on ligand (n)": r7.n_copies, "Enr. ≤ 7 Å": r7.enrichment,
                         "Enr. ≤ 4.5 Å": r4.enrichment, "Recall (%)": r7.recall,
                         "Enr. ≤ 4.5 Å, off ligand": off.enrichment}
    t = pd.DataFrame(rows).T
    fmt = pd.DataFrame({c: [f"{v:,.0f}" if "(n)" in c else (f"{v:.0f}" if "%" in c else f"{v:.2f}×")
                            for v in t[c]] for c in t.columns}, index=t.index)
    fmt.index.name = "Similarity group"
    save(fmt, "t16_residue_enrichment_by_group", "Interacting-residue enrichment, by similarity to the training set",
         csv=t, first_col_w=1.9, col_w=[1.6, 1.0, 1.15, 1.0, 1.85],
         note="Observed / random % of touched residues that interact with the ligand (1.00× = random). Boltz sample 0.\n"
              f"Copies ≤ {CUT:g} Å from the ligand, except the last column (in the pocket but > {CUT:g} Å from it).\n"
              + GROUP_NOTE)


# ---------------------------------------------------------------- t17, t17b, t18, t19
DEFS = [("hotspots", "Reference"), ("hotspots_extended", "Extended")]
EXT_NOTE = ("Extended probe groups: adds the nitrile N (acceptor), the carboxylate O (acceptors) and CH₃ of acetate, "
            "and NH₃⁺ as H-bond donor.")


def ti_ps(d):
    return pd.read_csv(RES / d / "probe_ti_ps.csv")


def spec(d):
    return pd.read_csv(RES / d / "specificity_summary.csv")


def hotspot_tables():
    order = probe_order()
    rows = {}
    for probe in order:
        row = {}
        for d, dl in DEFS:
            r = pick(ti_ps(d), probe=probe, pocket="all").iloc[0]
            row[(dl, "%TI")] = "–" if r.n_pos < MIN_POS else f"{r.pct_TI:.1f}"
            row[(dl, "%PS")] = f"{r.pct_PS:.1f}"
        rows[plab(probe)] = row
    t = pd.DataFrame(rows).T
    fmt = t.copy()
    fmt.columns = [c[1] for c in t.columns]
    fmt.index.name = "Probe"
    save(fmt, "t17_ti_ps_by_probe", "Crystal interactions reproduced by the probes (%TI / %PS)", csv=t,
         first_col_w=1.9, col_w=0.85, col_groups=[(dl, 2) for _, dl in DEFS],
         note=TI_NOTE + f" – : fewer than {MIN_POS} crystal positions.\nReference: probe groups of the reference "
              "table. " + EXT_NOTE)

    # t17b: por grupo de similitud, extendida
    d = ti_ps("hotspots_extended")
    rows = {}
    for probe in order:
        row = {}
        for g in GK:
            r = pick(d, probe=probe, pocket=g)
            if r.empty:
                row[(g, "%TI")] = row[(g, "%PS")] = "–"
                continue
            r = r.iloc[0]
            row[(g, "%TI")] = "–" if r.n_pos < MIN_POS else f"{r.pct_TI:.1f}"
            row[(g, "%PS")] = f"{r.pct_PS:.1f}"
        rows[plab(probe)] = row
    t = pd.DataFrame(rows).T
    fmt = t.copy()
    fmt.columns = [c[1] for c in t.columns]
    fmt.index.name = "Probe"
    save(fmt, "t17b_ti_ps_by_group", "Crystal interactions reproduced by the probes (%TI / %PS), by similarity group",
         csv=d.set_index(["probe", "pocket"]), first_col_w=1.9, col_w=0.72,
         col_groups=[(GLAB[g], 2) for g in GK],
         note=TI_NOTE + f" – : fewer than {MIN_POS} crystal positions.\n" + EXT_NOTE + "\n" + GROUP_NOTE)

    # t18: especificidad por sonda, extendida
    sp = spec("hotspots_extended")
    rows = {}
    for probe in order:
        r = pick(sp, probe=probe, group="all", pocket="all").iloc[0]
        rows[plab(probe)] = {"Groups (n)": f"{r.n_sites:,.0f}",
                             "Correct type (obs / rand)": f"{r.correct_obs:.0f} / {r.correct_exp:.0f}",
                             "Enrichment": f"{r.enrichment:.2f}×", "z": f"{r.z:.1f}"}
    fmt = pd.DataFrame(rows).T
    fmt.index.name = "Probe"
    save(fmt, "t18_chemical_specificity",
         "When a probe group lies on a ligand interaction, is it the right type?", csv=fmt,
         first_col_w=1.9, col_w=[0.95, 2.0, 1.05, 0.6],
         note="Probe groups < 1.5 Å from any ligand interaction position. Correct type: the position is of a type the "
              "group represents.\nRandom: types of the nearby positions drawn from all interaction positions of that "
              "ligand (hypergeometric). Extended probe groups; Boltz sample 0.")

    # t19: %TI, %PS y especificidad por grupo
    rows = {}
    for g in GK:
        r = pick(d, probe="all", pocket=g).iloc[0]
        s = pick(sp, probe="all", group="all", pocket=g).iloc[0]
        rows[GLAB[g]] = {"%TI": r.pct_TI, "%PS": r.pct_PS, "Specificity": s.enrichment, "z": s.z}
    t = pd.DataFrame(rows).T
    fmt = pd.DataFrame({"%TI": t["%TI"].map(pct), "%PS": t["%PS"].map(pct),
                        "Specificity": t.Specificity.map("{:.2f}×".format), "z": t.z.map("{:.1f}".format)})
    fmt.index.name = "Similarity group"
    save(fmt, "t19_ti_by_group", "Reproduced interactions (%TI / %PS) and chemical specificity, by similarity group",
         csv=t, first_col_w=1.9, col_w=0.95,
         note=TI_NOTE + "\nSpecificity: observed / random % of probe groups on an interaction of their own type "
                        "(see t18). " + EXT_NOTE + "\n" + GROUP_NOTE)


# ---------------------------------------------------------------- t21, t22
def model_tables():
    pos = pd.read_csv(RES / "models" / "position_x1.csv")
    pos = pos[pos.pocket.isin(GROUPS)]
    runs = pd.read_csv(RES / "probe_runs.csv", low_memory=False, usecols=["run", "model", "best_min_dist"])
    runs = runs[runs.run.isin(pos.run)]

    def sel(d, g):
        return d if g == "all" else d[d.pocket == g]

    hm = runs.merge(pos[["run", "pocket"]], on="run")
    hm["hit"] = hm.best_min_dist <= CUT
    rows = {}
    for m in range(5):
        rows[f"Sample {m}" + (" (top confidence)" if m == 0 else "")] = {
            g: 100 * sel(hm[hm.model == m], g).hit.mean() for g in GK}
    rows["Any of the 5 samples"] = {g: 100 * (sel(pos, g).n_models_hit > 0).mean() for g in GK}
    rows["Consensus sample"] = {g: 100 * sel(pos, g).hit_consensus.mean() for g in GK}
    t = pd.DataFrame(rows).T[GK]
    fmt = t.map(pct).astype(object)
    fmt.columns = [GLAB[g] for g in GK]
    fmt.index.name = "Boltz-2 sample"
    n = {g: len(sel(pos, g)) for g in GK}
    save(fmt, "t21_hit_by_sample", "Hit rate (%) of each Boltz-2 sample, by similarity group", csv=t,
         first_col_w=2.6, col_w=1.0,
         note=COMMON_NOTE + "\nSamples ranked by Boltz-2 confidence score (sample 0 = highest). Runs with all 5 samples "
              "passing QC: " + ", ".join(f"{GLAB[g].lower()} {n[g]}" for g in GK) + ".\nConsensus: sample 0 if it "
              "is in the largest group of samples with probe centroids < 2 Å apart, otherwise a sample of that group.")

    bins = [("5", [5]), ("3–4", [3, 4]), ("1–2", [1, 2])]
    rows = {}
    for g in GK:
        d = sel(pos, g)
        row = {"All 5 agree (% runs)": f"{100 * (d.group_size == 5).mean():.0f}"}
        for lab, sizes in bins:
            dd = d[d.group_size.isin(sizes)]
            row[f"Hit, {lab} agree"] = pct(100 * dd.hit_m0.mean()) if len(dd) else "–"
        row["Spread (Å)"] = f"{d.spread.median():.1f}"
        rows[GLAB[g]] = row
    fmt = pd.DataFrame(rows).T
    fmt.index.name = "Similarity group"
    save(fmt, "t22_sample_agreement", "Agreement between the 5 Boltz-2 samples and hit rate", csv=fmt,
         first_col_w=1.9, col_w=[1.85, 1.15, 1.25, 1.25, 1.05],
         note="Agreement: size of the largest group of samples whose probe centroids are all < 2 Å apart (crystal "
              "frame). Hit: sample 0 within 2.5 Å\nof the crystal ligand, among runs with that agreement. Spread: "
              "median distance of the 5 probe centroids to their medoid (median over runs).")


# ---------------------------------------------------------------- t23, t24, t25
def combo_tables(cfg):
    runs = load_runs(cfg)
    pocket = runs.groupby("case_id").pocket.first()
    h0 = runs[runs.model == 0].pivot(index="case_id", columns="probe", values="hit").astype("boolean")
    h01 = runs[runs.model.isin([0, 1])].groupby(["case_id", "probe"]).hit.any().unstack()
    h01 = h01.astype("boolean").where(runs[runs.model.isin([0, 1])].groupby(["case_id", "probe"]).size()
                                      .unstack() == 2)
    probes = h0.mean().sort_values(ascending=False).index.tolist()

    def rate(hit, ok):
        out = {}
        for g in GK:
            s = ((pocket.reindex(ok.index) == g) | (g == "all")) & ok
            out[g] = 100 * hit[s].sum() / s.sum() if s.sum() else np.nan
            out[g + "_n"] = int(s.sum())
        return out

    rows = {}
    for a in probes:
        ok = h0[a].notna()
        rows[a.capitalize()] = rate(h0[a].fillna(False), ok) | {"kind": "single"}
        ok2 = h01[a].notna()
        rows[f"{a.capitalize()} ×2 samples"] = rate(h01[a].fillna(False), ok2) | {"kind": "x2"}
    for a, b in combinations(probes, 2):
        ok = h0[a].notna() & h0[b].notna()
        r = rate(h0[a].fillna(False) | h0[b].fillna(False), ok)
        best = max(rate(h0[a].fillna(False), ok)["all"], rate(h0[b].fillna(False), ok)["all"])
        rows[f"{a.capitalize()} + {b.capitalize()}"] = r | {"kind": "pair", "gain": r["all"] - best}
    t = pd.DataFrame(rows).T
    t.index.name = "Probes"
    t.to_csv(OUT / "t23_probe_pairs.csv")
    shade, lo, hi = shader(t[GK].astype(float).values)

    show = t[t.kind == "pair"].sort_values("gain", ascending=False)
    v = show[GK].astype(float)
    fmt = v.map(pct).astype(object)
    fmt["Gain"] = [f"+{g:.1f}" for g in show.gain]
    colors = v.map(shade)
    colors["Gain"] = None
    fmt.columns = colors.columns = [GLAB[g] for g in GK] + ["Gain"]
    fmt.index.name = "Probes"
    x2 = t[t.kind == "x2"]
    note = (COMMON_NOTE + "\nBoltz sample 0. Pair: hit if either probe hits; only cases where both probes were run. "
            "Gain: pair minus the better probe\nof the pair alone (All, same cases); rows sorted by gain. Reference, "
            "same probe twice (Boltz samples 0 or 1), All:\n"
            + ", ".join(f"{i.split()[0]} {r['all']:.1f}" for i, r in x2.iloc[:4].iterrows()) + ", "
            + ", ".join(f"{i.split()[0]} {r['all']:.1f}" for i, r in x2.iloc[4:].iterrows()) + ".\n"
            + f"Shading: {lo:.0f} % (lightest) to {hi:.0f} % (darkest).")
    draw_table(fmt, "Hit rate (%) with two probes combined, by similarity group", OUT / "t23_probe_pairs.png",
               note=note, bold_last_col=False, first_col_w=3.0, col_w=0.95, cell_colors=colors)
    print("t23_probe_pairs.png")

    labs = [p.capitalize() for p in probes]
    m = pd.DataFrame(np.nan, index=labs, columns=labs)
    for i, a in enumerate(labs):
        m.loc[a, a] = t.loc[a, "all"]
        for b in labs[i + 1:]:
            m.loc[a, b] = m.loc[b, a] = t.loc[f"{a} + {b}", "all"]
    m.index.name = "Probe"
    m.to_csv(OUT / "t23_probe_pairs_matrix.csv")
    draw_table(m.map(pct).astype(object), "Hit rate (%) with two probes combined, all cases",
               OUT / "t23_probe_pairs_matrix.png", bold_last_col=False, first_col_w=2.0, col_w=1.6,
               cell_colors=m.map(shade),
               note=COMMON_NOTE + "\nDiagonal: probe alone. Off-diagonal: hit if either probe hits (same cases). "
                    "Boltz sample 0.\n" + f"Shading: {lo:.0f} % (lightest) to {hi:.0f} % (darkest).")
    print("t23_probe_pairs_matrix.png")

    # t24: trios
    def crate(combo, ok):
        hit = h0.loc[ok, list(combo)].fillna(False).any(axis=1)
        pk = pocket.reindex(hit.index)
        return {g: 100 * hit[(pk == g) | (g == "all")].mean() for g in GK}

    rows = {}
    for c in combinations(probes, 3):
        ok = h0[list(c)].notna().all(axis=1)
        r = crate(c, ok)
        single = max(crate((a,), ok)["all"] for a in c)
        pair = max(crate(p2, ok)["all"] for p2 in combinations(c, 2))
        rows[" + ".join(a.capitalize() for a in c)] = r | {"all_n": int(ok.sum()), "gain_single": r["all"] - single,
                                                            "gain_pair": r["all"] - pair}
    t3 = pd.DataFrame(rows).T.sort_values("gain_single", ascending=False)
    t3.index.name = "Probes"
    t3.to_csv(OUT / "t24_probe_triples.csv")
    v = t3[GK].astype(float)
    fmt = v.map(pct).astype(object)
    fmt["Gain vs 1"] = [f"+{g:.1f}" for g in t3.gain_single]
    fmt["Gain vs 2"] = [f"+{g:.1f}" for g in t3.gain_pair]
    colors = v.map(shade)
    colors["Gain vs 1"] = colors["Gain vs 2"] = None
    fmt.columns = colors.columns = [GLAB[g] for g in GK] + ["Gain vs 1", "Gain vs 2"]
    fmt.index.name = "Probes"
    draw_table(fmt, "Hit rate (%) with three probes combined, by similarity group", OUT / "t24_probe_triples.png",
               bold_last_col=False, first_col_w=4.2, col_w=[0.95] * len(GK) + [1.15, 1.15], cell_colors=colors,
               note=COMMON_NOTE + "\nBoltz sample 0. Triple: hit if any of the three probes hits; only cases where all "
                    "three were run.\nGain vs 1 / vs 2: triple minus the best single probe / best pair within the "
                    "triple (All, same cases). Sorted by Gain vs 1.\n"
                    + f"Shading: {lo:.0f} % (lightest) to {hi:.0f} % (darkest), same scale as t23.")
    print("t24_probe_triples.png")

    # t25: mejor combinacion de k sondas
    rows, prev = {}, None
    for k in range(1, len(probes) + 1):
        best = None
        for c in combinations(probes, k):
            ok = h0[list(c)].notna().all(axis=1)
            r = crate(c, ok) | {"n": int(ok.sum()), "combo": c}
            if best is None or r["all"] > best["all"]:
                best = r
        added = best["combo"] if prev is None else [a for a in best["combo"] if a not in prev["combo"]]
        rows[k] = best | {"probes": " + ".join(a.capitalize() for a in best["combo"]),
                          "added": ", ".join(a.capitalize() for a in added),
                          "gain": np.nan if prev is None else best["all"] - prev["all"]}
        prev = best
    tk = pd.DataFrame(rows).T
    tk.index.name = "k"
    tk.drop(columns="combo").to_csv(OUT / "t25_best_k_probes.csv")
    v = tk[GK].astype(float)
    fmt = v.map(pct).astype(object)
    fmt.insert(0, "Added probe(s)", tk["added"])
    fmt["Gain"] = ["" if pd.isna(g) else f"+{g:.1f}" for g in tk.gain]
    colors = v.map(shade)
    colors.insert(0, "Added probe(s)", None)
    colors["Gain"] = None
    fmt.columns = colors.columns = ["Added probe(s)"] + [GLAB[g] for g in GK] + ["Gain"]
    fmt.index = colors.index = [f"{k} probe{'s' if k > 1 else ''}" for k in tk.index]
    fmt.index.name = "Probes"
    draw_table(fmt, "Best combination of k probes: hit rate (%) by similarity group", OUT / "t25_best_k_probes.png",
               bold_last_col=False, first_col_w=1.4, col_w=[3.0] + [0.95] * len(GK) + [0.85], cell_colors=colors,
               note=COMMON_NOTE + "\nFor each k, the combination of k probes with the highest hit rate (All); hit if "
                    "any probe hits; only cases where\nall k probes were run. Added probe(s): probes added to the best "
                    "combination of k−1. Gain: All minus the best of k−1.\nBoltz sample 0. "
                    + f"Shading: {lo:.0f} % (lightest) to {hi:.0f} % (darkest).")
    print("t25_best_k_probes.png")
    print(tk[["probes", "all", "gain", "n"]].to_string())


def main():
    global RES, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config" / "rnp.yaml"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    RES = Path(cfg["results_dir"])
    OUT = RES / "summary"
    OUT.mkdir(parents=True, exist_ok=True)
    hit_tables(cfg)
    residue_tables()
    hotspot_tables()
    model_tables()
    combo_tables(cfg)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Curvas ROC de las metricas de confianza de Boltz para separar aciertos.

Positivo = la sonda cae sobre el ligando del cristal (algun atomo pesado a <= CUT A de un
atomo pesado del ligando), mismo criterio que las tablas del paper (summary_tables.py).
Apo + holo juntos, model_0, QC y tipos de bolsillo como en summary_tables.

Dos unidades:
  - por copia:      cada copia de sonda es una observacion (positivo = esa copia en el ligando).
                    probe pLDDT / PAE son de la copia; las metricas globales se repiten.
  - por prediccion: positivo = al menos una copia en el ligando. probe pLDDT = maximo de las
                    copias, probe PAE = minimo (no se usa la copia mas cercana: filtraria la etiqueta).
Con 1 copia las dos unidades coinciden.

IC 95 % del AUC por bootstrap remuestreando casos (las copias y predicciones de un mismo
caso no son independientes).

Salidas (results_paper/roc/):
  roc_auc.csv          AUC e IC por unidad, copias y metrica
  roc_curves.png       curvas: filas = unidad, columnas = 1/3/5 copias
  roc_auc_table.png    tabla de AUC [IC]
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from silc_boltz.tables import draw_table  # noqa: E402

CUT = 2.5
CONCS = [1, 3, 5]
POCKETS = ["rigid", "flexible", "cryptic"]
N_BOOT = 1000
OUT = ROOT / "results_paper" / "roc"

# (columna, etiqueta, signo): signo -1 si "menor = mas confianza"
METRICS = [
    ("probe_plddt", "probe pLDDT", 1),
    ("probe_pae", "probe interface PAE", -1),
    ("iptm_chain", "probe chain ipTM", 1),
    ("iptm", "ipTM", 1),
    ("confidence_score", "confidence score", 1),
    ("complex_iplddt", "complex ipLDDT", 1),
    ("complex_ipde", "complex iPDE", -1),
    ("complex_plddt", "complex pLDDT", 1),
    ("complex_pde", "complex PDE", -1),
    ("ptm", "pTM", 1),
]
PER_COPY = ["probe_plddt", "probe_pae", "iptm_chain"]   # varian copia por copia
GLOBAL = [m for m, _, _ in METRICS if m not in PER_COPY]
# Las que se dibujan (el resto solo en la tabla). Paleta categorica de referencia (dataviz).
PLOT = {"probe_plddt": "#2a78d6", "probe_pae": "#eb6834", "iptm_chain": "#1baf7a",
        "confidence_score": "#eda100", "complex_iplddt": "#e87ba4", "iptm": "#6250d6"}

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 9, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def auc(score, label):
    """AUC ROC (Mann-Whitney) con empates promediados; NaN si falta una clase."""
    npos = label.sum()
    nneg = len(label) - npos
    if npos == 0 or nneg == 0:
        return np.nan
    r = rankdata(score)
    return float((r[label].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def roc_points(score, label):
    order = np.argsort(-score, kind="mergesort")
    s, y = score[order], label[order]
    last = np.r_[np.diff(s) != 0, True]       # ultimo indice de cada valor (empates juntos)
    tp, fp = np.cumsum(y)[last], np.cumsum(~y)[last]
    return np.r_[0, fp / fp[-1]], np.r_[0, tp / tp[-1]]


def boot_ci(df, col, sign, rng):
    """IC 95 % remuestreando casos."""
    groups = [g for _, g in df.groupby("case_id")]
    sc = [sign * g[col].to_numpy(float) for g in groups]
    lb = [g.hit.to_numpy(bool) for g in groups]
    vals = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(groups), len(groups))
        vals.append(auc(np.concatenate([sc[i] for i in idx]), np.concatenate([lb[i] for i in idx])))
    return np.nanpercentile(vals, [2.5, 97.5])


def common_pairs():
    """Pares (set, case_id, probe) corridos con 1, 3 y 5 copias (los de la Tabla 1)."""
    f = ROOT / "results_paper" / "summary" / "common_pairs_cases.csv"
    if not f.exists():
        sys.exit(f"falta {f}; corre antes: python scripts/common_pairs_list.py")
    return set(map(tuple, pd.read_csv(f)[["set", "case_id", "probe"]].values))


def load(subset="all"):
    cfg = yaml.safe_load(open(ROOT / "config" / "apo.yaml"))
    qc = cfg["qc"]
    cls = pd.read_csv(ROOT / "config" / cfg["pocket_classification"], usecols=["system", "classification"])
    cls = cls.rename(columns={"system": "case_id", "classification": "pocket"})
    preds, copies = [], []
    for s in ["apo", "holo"]:
        r = pd.read_csv(ROOT / f"results_{s}" / "probe_runs.csv")
        st = pd.read_csv(ROOT / f"results_{s}" / "reference_sites.csv")
        good = set(st[st.lig_match.isin(qc["lig_match_ok"])].case_id)
        r = r[(r.status == "ok") & r.case_id.isin(good) & (r.align_rmsd <= qc["max_align_rmsd"])
              & (r.seq_identity >= qc["min_seq_identity"]) & (r.model == 0)]
        r = r.merge(cls, on="case_id").query("pocket in @POCKETS").copy()
        r["set"] = s
        c = pd.read_csv(ROOT / f"results_{s}" / "probe_copies.csv")
        c = c[c.model == 0].merge(r[["run", "case_id", "conc", "set", "probe"] + GLOBAL], on="run")
        ich = ROOT / f"results_{s}" / "probe_chain_iptm.csv"
        if ich.exists():
            c = c.merge(pd.read_csv(ich), on=["run", "model", "probe_chain"], how="left")
        else:
            c["iptm_chain"] = np.nan
        c["hit"] = c.min_dist <= CUT
        agg = c.groupby("run").agg(probe_plddt=("probe_plddt", "max"), probe_pae=("probe_pae", "min"),
                                   iptm_chain=("iptm_chain", "max"), hit=("hit", "any"))
        r = r.drop(columns=[x for x in PER_COPY + ["hit"] if x in r]).merge(agg, on="run")
        preds.append(r)
        copies.append(c)
    preds, copies = pd.concat(preds, ignore_index=True), pd.concat(copies, ignore_index=True)
    if subset == "common":
        keep = common_pairs()
        sel = lambda d: d[[k in keep for k in zip(d.set, d.case_id, d.probe)]]
        preds, copies = sel(preds), sel(copies)
    return preds, copies


# rampa azul de referencia (dataviz), 0.50 (azar) -> 0.75; AUC es magnitud, un solo tono
AUC_RAMP = ["#f4f9fe", "#dcebfc", "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec"]
AUC_LO, AUC_HI = 0.50, 0.75


def auc_heatmap(tab, order, cols, suf, sub_note):
    """Heatmap de los AUC: filas = metrica, columnas = unidad x numero de copias."""
    from matplotlib.colors import LinearSegmentedColormap, to_hex
    cmap = LinearSegmentedColormap.from_list("auc_blue", AUC_RAMP)
    v = tab.pivot(index="label", columns=["unit", "conc"], values="auc").loc[order, cols]
    v.columns = [f"{c} cop{'y' if c == 1 else 'ies'}" for _, c in cols]
    v.index.name = "Metric"
    colors = v.map(lambda x: to_hex(cmap(np.clip((x - AUC_LO) / (AUC_HI - AUC_LO), 0, 1))))
    draw_table(v.map(lambda x: f"{x:.2f}").astype(object),
               f"AUC ROC: Boltz confidence vs probe on the ligand (≤ {CUT:g} Å)" + sub_note,
               OUT / f"roc_auc_heatmap{suf}.png", col_groups=[("Per copy", 3), ("Per prediction", 3)],
               bold_last_col=False, first_col_w=2.3, col_w=1.1, cell_colors=colors,
               note="Positive: a probe heavy atom ≤ 2.5 Å from a crystal-ligand heavy atom. Boltz sample 0,\n"
                    "apo and holo pooled. Per copy: each probe copy is one observation; per prediction: a hit "
                    "is\nany copy on the site (probe pLDDT = max over copies, probe PAE = min). "
                    f"Shading: {AUC_LO:.2f} (chance) to {AUC_HI:.2f}.")
    v.to_csv(OUT / f"roc_auc_heatmap{suf}.csv", float_format="%.3f")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subset", default="all", choices=["all", "common"],
                    help="common: solo los pares caso-sonda corridos con 1, 3 y 5 copias (Tabla 1)")
    args = ap.parse_args()
    suf = "_common" if args.subset == "common" else ""
    sub_note = (" · case–probe pairs common to 1, 3 and 5 copies" if args.subset == "common" else "")
    OUT.mkdir(parents=True, exist_ok=True)
    preds, copies = load(args.subset)
    # el caso del bootstrap es el sistema (mismo case_id en apo y holo = mismo bolsillo)
    data = {"copy": copies, "prediction": preds}
    rng = np.random.default_rng(0)
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.4), sharex=True, sharey=True)
    for i, (unit, df) in enumerate(data.items()):
        for j, conc in enumerate(CONCS):
            d = df[df.conc == conc]
            ax = axes[i, j]
            ax.plot([0, 1], [0, 1], color=AXIS, lw=0.8, ls="--")
            for col, lab, sign in METRICS:
                ok = d[col].notna()
                sc, lb = sign * d.loc[ok, col].to_numpy(float), d.loc[ok, "hit"].to_numpy(bool)
                a = auc(sc, lb)
                lo, hi = boot_ci(d[ok], col, sign, rng)
                rows.append(dict(unit=unit, conc=conc, metric=col, label=lab, auc=a, ci_lo=lo, ci_hi=hi,
                                 n=len(lb), n_pos=int(lb.sum()), n_cases=d.case_id.nunique()))
                if col in PLOT:
                    fx, fy = roc_points(sc, lb)
                    ax.plot(fx, fy, color=PLOT[col], lw=1.4, label=f"{lab}  {a:.2f}")
            n, npos = len(d), int(d.hit.sum())
            ax.set_title(f"{'Per copy' if unit == 'copy' else 'Per prediction'} · {conc} "
                         f"cop{'y' if conc == 1 else 'ies'}", loc="left")
            ax.text(0.98, 0.02, f"n = {n:,}  ({npos / n:.0%} positive)", ha="right", va="bottom",
                    transform=ax.transAxes, color=MUTED, fontsize=8)
            ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.07), fontsize=7.5, title="AUC",
                      title_fontsize=7.5, handlelength=1.4)
            ax.set_aspect("equal")
    for ax in axes[-1]:
        ax.set_xlabel("False positive rate")
    for ax in axes[:, 0]:
        ax.set_ylabel("True positive rate")
    fig.suptitle(f"Boltz confidence vs probe on the crystal ligand (≤ {CUT:g} Å), apo + holo, model_0"
                 + sub_note, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / f"roc_curves{suf}.png")
    plt.close(fig)

    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / f"roc_auc{suf}.csv", index=False, float_format="%.4f")

    # tabla: filas = metrica (orden por AUC por prediccion, 1 copia), columnas = unidad x copias
    tab["txt"] = tab.apply(lambda r: f"{r.auc:.2f} [{r.ci_lo:.2f}–{r.ci_hi:.2f}]", axis=1)
    order = (tab[(tab.unit == "prediction") & (tab.conc == 1)].sort_values("auc", ascending=False).label)
    cols = [(u, c) for u in ["copy", "prediction"] for c in CONCS]
    fmt = tab.pivot(index="label", columns=["unit", "conc"], values="txt").loc[order, cols]
    fmt.columns = [f"{c} cop{'y' if c == 1 else 'ies'}" for _, c in cols]
    fmt.index.name = "Metric"
    nrow = tab[tab.metric == "iptm"].set_index(["unit", "conc"]).loc[cols]
    fmt.loc["Observations (n)"] = [f"{v:,}" for v in nrow.n]
    fmt.loc["Positive (%)"] = [f"{100 * p / n:.0f}" for p, n in zip(nrow.n_pos, nrow.n)]
    draw_table(fmt, f"AUC ROC [95 % CI, bootstrap by case]: probe on the ligand (≤ {CUT:g} Å)" + sub_note,
               OUT / f"roc_auc_table{suf}.png", col_groups=[("Per copy", 3), ("Per prediction", 3)],
               bold_last_col=False, first_col_w=2.3, col_w=1.45)
    fmt.to_csv(OUT / f"roc_auc_table{suf}.csv")
    auc_heatmap(tab, order, cols, suf, sub_note)
    print(fmt.to_string())
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()

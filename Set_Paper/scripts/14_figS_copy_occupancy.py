#!/usr/bin/env python3
"""Figura S4 del SI enviado (seccion S3): donde caen las copias de sonda al aumentar su numero.

Reemplaza la tabla de ocupancia por un grafico de barras apiladas. Muestra por que
agregar copias da rendimientos decrecientes: el sitio se satura en 1-2 copias y las
copias extra no entran al bolsillo sino que se van afuera.

Panel A: ubicacion de TODAS las copias de sonda (% de copias), por numero de copias.
  on the ligand        atomo pesado a <= 2.5 A de un atomo pesado del ligando cristalografico
  in the site          a <= 4 A de un residuo del sitio (residuos a <= 7 A del ligando), sin
                       estar sobre el ligando
  outside the site     ninguna de las anteriores
Panel B: % de predicciones segun cuantas de sus copias caen sobre el ligando (0, 1, 2, 3+).

SET COMUN (pares caso-sonda con QC ok en x1, x3 y x5), Boltz sample 0, apo + holo agrupados.

  python scripts/14_figS_copy_occupancy.py

Salidas (Set_Paper/results_paper/):
  figS_copy_occupancy.png / .csv       panel A
  figS_copy_occupancy_predictions.csv  panel B
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
REPL = PAPER.parent / "Set_Replicas"
sys.path.insert(0, str(REPL / "src"))
from silc_boltz.config import load_config  # noqa: E402

NEW_CLS = PAPER / "clasification" / "resumen_sistemas_clasificacion_Dic.csv"
POCKETS = ["rigid", "flexible", "cryptic"]
CONCS = [1, 3, 5]
CUT = 2.5
OUT = PAPER / "results_paper"

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID_C, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
LOC_C = {"on_ligand": "#1baf7a", "in_site": "#2a78d6", "outside": "#d6d4cb"}
LOC_L = {"on_ligand": "On the ligand", "in_site": "In the site, not on the ligand",
         "outside": "Outside the site"}
BIN_C = {"0": "#d6d4cb", "1": "#9ec5ef", "2": "#2a78d6", "3+": "#1b4f91"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 9, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID_C, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def load():
    cls = (pd.read_csv(NEW_CLS, usecols=["system", "classification"])
           .rename(columns={"system": "case_id", "classification": "pocket"}))
    parts = []
    for s in ("apo", "holo"):
        cfg = load_config(str(REPL / "config" / f"{s}.yaml"))
        res, qc = Path(cfg["results_dir"]), cfg["qc"]
        runs = pd.read_csv(res / "probe_runs.csv",
                           usecols=["run", "model", "case_id", "probe", "conc",
                                    "status", "align_rmsd", "seq_identity"])
        sites = pd.read_csv(res / "reference_sites.csv")
        good = set(sites.loc[sites.lig_match.isin(qc["lig_match_ok"]), "case_id"])
        runs = runs[(runs.model == 0) & runs.status.eq("ok") & runs.case_id.isin(good)
                    & (runs.align_rmsd <= qc["max_align_rmsd"])
                    & (runs.seq_identity >= qc["min_seq_identity"]) & runs.conc.isin(CONCS)]
        cop = pd.read_csv(res / "probe_copies.csv", usecols=["run", "model", "min_dist", "in_site"])
        cop = cop[cop.model == 0]
        parts.append(cop.merge(runs[["run", "case_id", "probe", "conc"]], on="run").assign(set=s))

    d = pd.concat(parts).merge(cls, on="case_id")
    d = d[d.pocket.isin(POCKETS)]
    k = d.groupby(["set", "case_id", "probe"]).conc.apply(lambda s: set(CONCS) <= set(s))
    keep = set(k[k].index)
    d = d[[x in keep for x in zip(d.set, d.case_id, d.probe)]].copy()
    d["loc"] = np.where(d.min_dist <= CUT, "on_ligand", np.where(d.in_site, "in_site", "outside"))
    return d


def main():
    d = load()
    order = ["on_ligand", "in_site", "outside"]
    loc = (d.groupby("conc")["loc"].value_counts(normalize=True).unstack()[order] * 100)
    n_cop = d.conc.value_counts().sort_index()

    p = d.assign(hit=d.min_dist <= CUT).groupby(["set", "case_id", "probe", "conc"]).hit.sum().reset_index()
    p["bin"] = p.hit.clip(upper=3).map({0: "0", 1: "1", 2: "2", 3: "3+"})
    bins = ["0", "1", "2", "3+"]
    pred = (p.groupby("conc")["bin"].value_counts(normalize=True).unstack().reindex(columns=bins)
            .fillna(0) * 100)
    det = 100 * p.assign(h=p.hit > 0).groupby("conc").h.mean()
    mean_hit = p[p.hit > 0].groupby("conc").hit.mean()
    n_pred = p.conc.value_counts().sort_index()

    print("Ubicacion de las copias (%):\n", loc.round(1).to_string(), sep="")
    print("\ncopias por punto:\n", n_cop.to_string(), sep="")
    print("\nPredicciones por nro de copias sobre el ligando (%):\n", pred.round(1).to_string(), sep="")
    print("\nDeteccion (>= 1 copia) %:\n", det.round(1).to_string(), sep="")
    print("\nMedia de copias sobre el ligando entre los aciertos:\n", mean_hit.round(2).to_string(), sep="")

    OUT.mkdir(exist_ok=True)
    loc.assign(n_copies=n_cop).to_csv(OUT / "figS_copy_occupancy.csv", float_format="%.1f")
    pred.assign(detection=det.round(1), mean_on_ligand=mean_hit.round(2),
                n_predictions=n_pred).to_csv(OUT / "figS_copy_occupancy_predictions.csv",
                                             float_format="%.1f")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
    x = np.arange(len(CONCS))

    ax = axes[0]
    bottom = np.zeros(len(CONCS))
    for k in order:
        v = loc[k].to_numpy()
        ax.bar(x, v, 0.6, bottom=bottom, color=LOC_C[k], label=LOC_L[k],
               edgecolor=SURFACE, linewidth=0.8)
        for xi, (b, h) in enumerate(zip(bottom, v)):
            if h >= 6:
                ax.text(xi, b + h / 2, f"{h:.1f}", ha="center", va="center", fontsize=8.5,
                        color=SURFACE if k != "outside" else INK2, fontweight="bold")
        bottom += v
    ax.set_title("Location of every probe copy", pad=10)
    ax.set_ylabel("Probe copies (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8,
              labelcolor=INK2, handlelength=1.4, ncol=1)

    ax = axes[1]
    bottom = np.zeros(len(CONCS))
    for k in bins:
        v = pred[k].to_numpy()
        ax.bar(x, v, 0.6, bottom=bottom, color=BIN_C[k], label=f"{k} on the ligand",
               edgecolor=SURFACE, linewidth=0.8)
        for xi, (b, h) in enumerate(zip(bottom, v)):
            if h >= 6:
                ax.text(xi, b + h / 2, f"{h:.1f}", ha="center", va="center", fontsize=8.5,
                        color=INK2 if k == "0" else SURFACE, fontweight="bold")
        bottom += v
    for xi, c in enumerate(CONCS):
        ax.text(xi, 101.5, f"detected {det[c]:.1f} %", ha="center", va="bottom",
                fontsize=8, color=INK, fontweight="bold")
    ax.set_title("Copies on the ligand per prediction", pad=28)
    ax.set_ylabel("Predictions (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8,
              labelcolor=INK2, handlelength=1.4, ncol=2)

    for ax, tag in zip(axes, "AB"):
        ax.set_xticks(x)
        ax.set_xticklabels([f"{c} cop{'y' if c == 1 else 'ies'}" for c in CONCS])
        ax.set_xlabel("Probe copies in the prediction")
        ax.set_ylim(0, 100)
        ax.set_axisbelow(True)
        ax.grid(axis="x", visible=False)
        ax.text(-0.14, 1.06, tag, transform=ax.transAxes, fontsize=12, fontweight="bold", color=INK)

    fig.text(0.5, -0.19, "On the ligand: a probe heavy atom within 2.5 Å of a crystal-ligand heavy atom. In the site: "
             "within 4 Å of a site residue\n(a residue within 7 Å of the ligand) without being on the ligand. "
             f"Common set, Boltz-2 sample 0, apo and holo pooled;\n{n_pred.iloc[0]:,} predictions and "
             f"{n_cop.iloc[0]:,}, {n_cop.iloc[1]:,} and {n_cop.iloc[2]:,} probe copies at 1, 3 and 5 copies.",
             ha="center", va="top", fontsize=7.5, color=MUTED, linespacing=1.5)

    fig.savefig(OUT / "figS_copy_occupancy.png")
    print(f"\n{OUT}/figS_copy_occupancy.png")


if __name__ == "__main__":
    main()

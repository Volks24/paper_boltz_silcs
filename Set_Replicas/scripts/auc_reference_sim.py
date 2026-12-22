"""Figura didactica: como se ven dos distribuciones segun el AUC que separan."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from scipy.stats import norm
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from plddt_threshold import INK, INK2, MUTED, S1, S2, SURFACE, copies

plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10, "xtick.color": MUTED,
    "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "axes.grid": True,
    "grid.color": "#e1e0d9", "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})

# datos reales: etanol, 1 copia
c = copies(2.5, "all"); c = c[(c.conc == 1) & (c.probe == "ethanol")].dropna(subset=["probe_plddt"])
real_tp = c.loc[c.hit, "probe_plddt"].to_numpy(); real_fp = c.loc[~c.hit, "probe_plddt"].to_numpy()

rng = np.random.default_rng(0)
N = 4000
SD = 14.0                      # ancho parecido al de los datos reales
panels = [("Simulated", 0.50), ("Ethanol, real data", None), ("Simulated", 0.80), ("Simulated", 0.95)]
fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.0), sharey=True)
bins = np.linspace(0, 100, 41)

for ax, (kind, target) in zip(axes, panels):
    if target is None:
        tp, fp, auc_txt = real_tp, real_fp, "0.65"
    else:
        d = np.sqrt(2) * norm.ppf(target)          # separacion en sigmas para ese AUC
        fp = rng.normal(45 - d * SD / 2, SD, N)
        tp = rng.normal(45 + d * SD / 2, SD, N)
        auc_txt = f"{target:.2f}"
    for x, color, lab in ((fp, S2, "Off the site (FP)"), (tp, S1, "On the site (TP)")):
        w = np.ones_like(x) / len(x) * 100
        ax.hist(x, bins, weights=w, color=color, alpha=0.62, edgecolor=SURFACE, linewidth=0.5)
        ax.hist(x, bins, weights=w, histtype="step", color=color, linewidth=1.6)
    ax.set_title(f"AUC = {auc_txt}", loc="left", pad=6)
    ax.text(0.02, 0.86, kind, transform=ax.transAxes, fontsize=7.5, color=MUTED)
    ax.set_xlabel("Score (probe pLDDT scale)")
    ax.set_yticks([]); ax.grid(axis="x", visible=False); ax.set_xlim(0, 100)

axes[0].set_ylabel("Share of each group")
h = [plt.Line2D([], [], lw=3, color=S1, label="On the site (TP)"),
     plt.Line2D([], [], lw=3, color=S2, label="Off the site (FP)")]
axes[0].legend(handles=h, loc="lower left", bbox_to_anchor=(0, 1.22), ncol=2, fontsize=8.5, labelcolor=INK2)
fig.text(0.5, -0.04, "Each panel normalises both groups to their own total, so only the overlap matters. "
         "The three simulated panels are Gaussians\nplaced at the separation that produces that AUC; the "
         "second panel is the real ethanol data (1 copy per prediction).",
         ha="center", va="top", fontsize=7.5, color=MUTED, linespacing=1.5)
fig.subplots_adjust(wspace=0.08)
od = ROOT / "results_paper" / "parametros" / "referencia"
od.mkdir(parents=True, exist_ok=True)
out = od / "fig_auc_reference.png"
fig.savefig(out); print(f"-> {out}")

#!/usr/bin/env python3
"""Figura S7 del SI enviado (el archivo se sigue llamando figS3_probe_union.png, de una
numeracion anterior; ver TABLES.md): cobertura al combinar sondas.

Dos paneles, las dos metricas con seleccion codiciosa (en cada paso se agrega la sonda que
mas sube el valor global), 1 copia, muestra 0 de Boltz, apo + holo juntos:

  Izquierda  Deteccion del sitio: casos en los que alguna sonda del conjunto quedo sobre el
             ligando (atomo pesado a <= 2.5 A). Solo casos donde se corrieron todas las
             sondas del conjunto. Mismo criterio que summary_tables.py -> t25_best_k_probes.

  Derecha    Cobertura de interacciones: posiciones de interaccion del cristal cubiertas por
             alguna sonda del conjunto. Mismo criterio que probe_union.py -> t26.
             OJO: el denominador es fijo (todas las posiciones), no la capacidad de cada
             sonda como en la %TI de la Tabla 3; los valores no son comparables con esa tabla.

Lo unico que cambia respecto de lo publicado es la clasificacion de bolsillos.

  python scripts/08_figS3_union.py          # clasificacion nueva
  python scripts/08_figS3_union.py --old    # control: reproduce la figura publicada

Salidas (Set_Paper/results_paper/):
  figS3_probe_union.png, figS3_union_site.csv, figS3_union_interactions.csv
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
REPL = PAPER.parent / "Set_Replicas"

NEW_CLS = PAPER / "clasification" / "resumen_sistemas_clasificacion_Dic.csv"
OLD_CLS = REPL / "clasification" / "resumen_sistemas_clasificacion(2).csv"
POCKETS = ["rigid", "flexible", "cryptic"]
LABELS = {"rigid": "Rigid", "flexible": "Flexible", "cryptic": "Cryptic", "all": "All pockets"}
SETS = ["apo", "holo"]
CUT = 2.5
OUT = PAPER / "results_paper"

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
COLOR = {"rigid": "#2a78d6", "flexible": "#eb6834", "cryptic": "#1baf7a"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 9, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


# ---------------------------------------------------------------- panel izquierdo: sitio
def site_hits(cls):
    """Matriz caso x sonda con el acierto, muestra 0, 1 copia, QC ok."""
    out = []
    for s in SETS:
        qc = yaml.safe_load(open(REPL / "config" / f"{s}.yaml"))["qc"]
        r = pd.read_csv(REPL / f"results_{s}" / "probe_runs.csv")
        st = pd.read_csv(REPL / f"results_{s}" / "reference_sites.csv")
        good = set(st.loc[st.lig_match.isin(qc["lig_match_ok"]), "case_id"])
        r = r[r.status.eq("ok") & r.case_id.isin(good) & (r.align_rmsd <= qc["max_align_rmsd"])
              & (r.seq_identity >= qc["min_seq_identity"]) & (r.conc == 1) & (r.model == 0)].copy()
        r["case"] = s + "|" + r.case_id
        r["hit"] = r.best_min_dist <= CUT
        out.append(r)
    r = pd.concat(out).merge(cls, on="case_id")
    r = r[r.pocket.isin(POCKETS)]
    h = r.pivot(index="case", columns="probe", values="hit").astype("boolean")
    return h, r.groupby("case").pocket.first()


def site_greedy(h, pocket):
    probes = sorted(h.columns)

    def cov(ps):
        ok = h[list(ps)].notna().all(axis=1)
        hit = h[list(ps)].fillna(False).any(axis=1) & ok
        pk = pocket.reindex(h.index)
        out = {p: 100 * hit[ok & (pk == p)].sum() / max((ok & (pk == p)).sum(), 1) for p in POCKETS}
        out["all"] = 100 * hit[ok].sum() / max(ok.sum(), 1)
        out["n"] = int(ok.sum())
        return out

    chosen, rows = [], []
    for k in range(1, len(probes) + 1):
        c, p = max(((cov(chosen + [p]), p) for p in probes if p not in chosen),
                   key=lambda x: x[0]["all"])
        chosen.append(p)
        prev = rows[-1]["all"] if rows else 0
        rows.append(dict(k=k, added=p.capitalize(), probes=" + ".join(x.capitalize() for x in chosen),
                         gain=c["all"] - prev, **c))
    return pd.DataFrame(rows)


# ------------------------------------------------------- panel derecho: interacciones
def positions(cls):
    """Una fila por (caso, posicion, sonda): si esa sonda cubrio esa posicion."""
    d = []
    for s in SETS:
        t = pd.read_csv(REPL / f"results_{s}" / "hotspots_extended" / "x1" / "matches_real.csv.gz",
                        usecols=["case_id", "pos", "probe", "found"])
        t["case"] = s + "|" + t.case_id
        d.append(t)
    d = pd.concat(d, ignore_index=True).merge(cls, on="case_id")
    d = d[d.pocket.isin(POCKETS)]
    return d.groupby(["case", "pocket", "pos", "probe"], as_index=False).found.max()


def pos_greedy(d):
    allpos = d[["case", "pos", "pocket"]].drop_duplicates(["case", "pos"])
    probes = sorted(d.probe.unique())

    def cov(ps):
        hit = set(map(tuple, d[d.probe.isin(ps) & d.found][["case", "pos"]].drop_duplicates().values))
        c = allpos.assign(hit=[(a, b) in hit for a, b in zip(allpos.case, allpos.pos)])
        out = {p: 100 * c[c.pocket == p].hit.mean() for p in POCKETS}
        out["all"] = 100 * c.hit.mean()
        return out

    chosen, rows = [], []
    for k in range(1, len(probes) + 1):
        c, p = max(((cov(chosen + [p]), p) for p in probes if p not in chosen),
                   key=lambda x: x[0]["all"])
        chosen.append(p)
        prev = rows[-1]["all"] if rows else 0
        rows.append(dict(k=k, added=p.capitalize(), probes=" + ".join(x.capitalize() for x in chosen),
                         gain=c["all"] - prev, **c))
    return pd.DataFrame(rows), len(allpos)


def panel(ax, t, title, subtitle):
    for p in POCKETS:
        ax.plot(t.k, t[p], color=COLOR[p], lw=2, marker="o", ms=5,
                markeredgecolor=SURFACE, markeredgewidth=1.2, label=LABELS[p], zorder=3)
    ax.plot(t.k, t["all"], color=INK2, lw=1.6, ls="--", marker="o", ms=4,
            markeredgecolor=SURFACE, markeredgewidth=1, label=LABELS["all"], zorder=4)
    ends = sorted(((t[p].iloc[-1], p) for p in POCKETS + ["all"]), reverse=True)
    ys, gap = [], 4.2
    for v, _ in ends:
        ys.append(v if not ys else min(v, ys[-1] - gap))
    for (v, p), y in zip(ends, ys):
        ax.annotate(f"{v:.0f}%", (t.k.iloc[-1], y), xytext=(7, 0), textcoords="offset points",
                    va="center", fontsize=8, color=COLOR.get(p, INK2))
    ax.set_title(title, loc="left", pad=24)
    ax.text(0, 1.015, subtitle, transform=ax.transAxes, fontsize=8, color=MUTED, va="bottom")
    ax.set_xlabel("Number of probes in the set")
    ax.set_xticks(range(1, len(t) + 1))
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlim(0.7, len(t) + 1.1)
    ax.grid(axis="x", visible=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", action="store_true", help="control: clasificacion vieja")
    args = ap.parse_args()

    cls = (pd.read_csv(OLD_CLS if args.old else NEW_CLS, usecols=["system", "classification"])
           .rename(columns={"system": "case_id", "classification": "pocket"}))

    site = site_greedy(*site_hits(cls))
    ti, n_pos = pos_greedy(positions(cls))

    print("CLASIFICACION " + ("VIEJA (control)" if args.old else "NUEVA"))
    cols = ["k", "added", "all"] + POCKETS
    print("\nDeteccion del sitio:")
    print(site[cols + ["n", "gain"]].round(1).to_string(index=False))
    print(f"\nCobertura de interacciones ({n_pos:,} posiciones):")
    print(ti[cols + ["gain"]].round(1).to_string(index=False))
    if args.old:
        return

    OUT.mkdir(exist_ok=True)
    site.to_csv(OUT / "figS3_union_site.csv", index=False, float_format="%.2f")
    ti.to_csv(OUT / "figS3_union_interactions.csv", index=False, float_format="%.2f")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
    panel(axes[0], site, "Binding site detection", "Cases with a probe on the crystal ligand")
    panel(axes[1], ti, "Interaction coverage",
          f"Crystal interaction positions reproduced (n = {n_pos:,})")
    axes[0].set_ylabel("% covered by at least one probe of the set")
    axes[1].legend(loc="upper left", bbox_to_anchor=(0.02, 1.0), fontsize=8, labelcolor=INK2)
    fig.subplots_adjust(wspace=0.18)
    fig.savefig(OUT / "figS3_probe_union.png")
    plt.close(fig)
    print(f"\n{OUT}/figS3_probe_union.png")


if __name__ == "__main__":
    main()

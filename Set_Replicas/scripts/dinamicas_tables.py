#!/usr/bin/env python3
"""Tablas de resultados de Set_Dinamicas (28 pares apo/holo cripticos x 3 corridas).

Las tres sondas del set son phenol (IPH), acetate (ACT) y la mezcla de las dos en una
misma corrida (phenolacetate). Como Boltz escribe todos los ligandos con resname 'LIG',
la identidad de cada copia sale de results_dinamicas/probe_mol.csv (ver
scripts/dinamicas_probe_mol.py), no del PDB.

  T1  deteccion por sonda, una fila por sonda (+ el desglose de la mezcla)
  T2  en la mezcla, cuales de las dos caen en el sitio
  T3  una fila por caso, con la distancia minima de cada corrida (va al SI)

  python scripts/dinamicas_tables.py
  python scripts/dinamicas_tables.py --cut 2.0        # otro umbral de acierto

Salidas (results_paper/dinamicas/): t1_detection_by_probe, t2_mixture_joint,
t3_per_case, cada una en .png y .csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from silc_boltz.tables import draw_table  # noqa: E402

HIT_BG = "#e8f1fd"      # fondo de las celdas que aciertan (rampa azul de dataviz)
PLAIN = "#fcfcfb"


def load(res, cut):
    """Una fila por copia, con su molecula, el acierto y los metadatos de la prediccion."""
    runs = pd.read_csv(res / "probe_runs.csv")
    cop = pd.read_csv(res / "probe_copies.csv")
    mol = pd.read_csv(res / "probe_mol.csv")
    meta = ["run", "model", "probe", "case_id", "holo", "lig_resname", "status"]
    c = cop.merge(runs[meta], on=["run", "model"]).merge(mol, on=["run", "probe_chain"])
    c = c[c.status == "ok"].copy()
    c["hit"] = c.min_dist <= cut
    # el apo no esta en probe_runs; sale del indice
    idx = pd.read_csv(res / "index.csv", usecols=["case_id", "apo"]).drop_duplicates()
    return c.merge(idx, on="case_id", how="left")


def per_prediction(c):
    """Una fila por prediccion: acierta si ALGUNA de sus copias cae sobre el ligando."""
    return c.groupby(["run", "model", "probe", "case_id"], as_index=False).agg(
        hit=("hit", "any"), in_site=("in_site", "any"), min_dist=("min_dist", "min"))


def t1(c, res, od, cut):
    p = per_prediction(c)
    p0, c0 = p[p.model == 0], c[c.model == 0]
    rows = []

    def row(label, d, n_unit="predictions"):
        rows.append(dict(label=label, n=len(d), hit=100 * d.hit.mean(),
                         in_site=100 * d.in_site.mean(), med=d.min_dist.median()))

    row("Phenol", p0[p0.probe == "phenol"])
    row("Acetate", p0[p0.probe == "acetate"])
    row("Phenol + acetate (mixture)", p0[p0.probe == "phenolacetate"])
    mix = c0[c0.probe == "phenolacetate"]
    row("   · phenol in the mixture", mix[mix.mol == "phenol"])
    row("   · acetate in the mixture", mix[mix.mol == "acetate"])
    tab = pd.DataFrame(rows)
    tab.to_csv(od / "t1_detection_by_probe.csv", index=False, float_format="%.2f")

    # rango entre las 5 muestras de difusion, para la nota
    rng = {pr: (100 * g.groupby("model").hit.mean()).agg(["min", "max"])
           for pr, g in p.groupby("probe")}
    show = tab.set_index("label")
    show = pd.DataFrame({
        "n": show.n.map("{:.0f}".format),
        f"Hit ≤ {cut:g} Å": show.hit.map("{:.1f} %".format),
        "In site": show.in_site.map("{:.1f} %".format),
        "Median dist.": show.med.map("{:.2f} Å".format)})
    show.index.name = "Probe"
    draw_table(show, "Probe detection of the cryptic site — Set Dinamicas", od / "t1_detection_by_probe.png",
               bold_last_col=False, first_col_w=3.3, col_w=1.15,
               note=f"28 apo/holo pairs of cryptic pockets, one copy of each probe, Boltz sample 0. "
                    f"One row per prediction: it hits if ANY\nof its probe copies has a heavy atom ≤ {cut:g} Å "
                    f"from a crystal-ligand heavy atom; in site = ≤ 4 Å from a site residue (site =\nholo "
                    f"residues ≤ 7 Å from the ligand). The indented rows split the mixture by molecule. "
                    f"Across the 5 diffusion\nsamples the hit rate ranges "
                    + "; ".join(f"{k} {v['min']:.1f}–{v['max']:.1f} %" for k, v in sorted(rng.items()))
                    + ".\nThe identity of each copy comes from the input yaml (IPH / ACT), since Boltz writes "
                      "every ligand as 'LIG'.")
    return show


def t2(c, res, od, cut):
    mix = c[c.probe == "phenolacetate"]
    w_hit = mix.pivot_table(index=["case_id", "model"], columns="mol", values="hit").astype(bool)
    w_site = mix.pivot_table(index=["case_id", "model"], columns="mol", values="in_site").astype(bool)

    def split(x):
        return pd.Series({"Both probes": (x.phenol & x.acetate).mean(),
                          "Only phenol": (x.phenol & ~x.acetate).mean(),
                          "Only acetate": (~x.phenol & x.acetate).mean(),
                          "Neither": (~x.phenol & ~x.acetate).mean()})

    tab = pd.DataFrame({f"≤ {cut:g} Å from the ligand": split(w_hit), "In the site (≤ 4 Å)": split(w_site)})
    (100 * tab).round(1).to_csv(od / "t2_mixture_joint.csv", float_format="%.1f")

    # separacion fenol-acetato segun quien acierte, para la nota
    at = pd.read_csv(res / "probe_atoms.csv.gz").merge(pd.read_csv(res / "probe_mol.csv"),
                                                       on=["run", "probe_chain"])
    at = at[at.run.isin(mix.run.unique())]
    sep = {}
    for (run, model), g in at.groupby(["run", "model"]):
        p = g[g.mol == "phenol"][["x", "y", "z"]].to_numpy()
        q = g[g.mol == "acetate"][["x", "y", "z"]].to_numpy()
        if len(p) and len(q):
            sep[(run, model)] = float(np.min(np.linalg.norm(p[:, None] - q[None], axis=2)))
    s = mix.drop_duplicates(["run", "model"]).set_index(["run", "model"]).index.map(sep)
    k = w_hit.reset_index(drop=True)
    d_both = np.nanmedian([v for v, b in zip(s, (k.phenol & k.acetate)) if b])
    d_rest = np.nanmedian([v for v, b in zip(s, (k.phenol & k.acetate)) if not b])

    show = (100 * tab).map("{:.1f} %".format)
    show.index.name = "Which probe is on target"
    draw_table(show, "In the mixture, do both probes reach the site?", od / "t2_mixture_joint.png",
               bold_last_col=False, first_col_w=3.0, col_w=1.75,
               note=f"The {len(w_hit):,} mixture predictions (28 cases × 5 diffusion samples), one copy of "
                    f"phenol and one of acetate each.\nBoth criteria are per copy, so the four rows are "
                    f"exclusive and add to 100 %.\nWhen both probes are on target they sit "
                    f"{d_both:.1f} Å apart (closest heavy atoms), against {d_rest:.1f} Å otherwise: they "
                    f"occupy\ndifferent subsites of the same pocket rather than the same spot.")
    return show


def t3(c, res, od, cut):
    c0 = c[c.model == 0].copy()
    c0["col"] = np.where(c0.probe == "phenolacetate", "Mix: " + c0.mol, c0.probe.str.capitalize())
    cols = ["Phenol", "Acetate", "Mix: phenol", "Mix: acetate"]
    v = c0.pivot_table(index=["apo", "holo", "lig_resname"], columns="col", values="min_dist")[cols]
    v = v.sort_index()
    idx = [f"{a} → {h}  ({l})" for a, h, l in v.index]
    show = v.map(lambda x: f"{x:.2f}" if pd.notna(x) else "–")
    show.index = idx
    show.index.name = "Apo → holo (ligand)"
    colors = v.map(lambda x: HIT_BG if pd.notna(x) and x <= cut else PLAIN)
    colors.index, colors.columns = show.index, show.columns
    v.round(2).to_csv(od / "t3_per_case.csv")
    draw_table(show, f"Closest probe–ligand distance per case (Å) — Set Dinamicas",
               od / "t3_per_case.png", bold_last_col=False, first_col_w=2.9, col_w=1.25,
               cell_colors=colors,
               note=f"Boltz sample 0; distance from the closest probe heavy atom to a crystal-ligand heavy "
                    f"atom, after Cα\nsuperposition on the holo crystal. Shaded: ≤ {cut:g} Å (counted as a "
                    f"hit). 'Mix' = the phenol + acetate run,\nsplit by molecule. All 28 pockets are "
                    f"cryptic; 5CU6/5CU4 is listed as flexible in the older pocket\nclassification table.")
    return show


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results_dinamicas")
    ap.add_argument("--out-dir", default="results_paper/dinamicas")
    ap.add_argument("--cut", type=float, default=2.5, help="umbral de acierto sonda-ligando (A)")
    args = ap.parse_args()

    res = ROOT / args.results
    od = ROOT / args.out_dir
    od.mkdir(parents=True, exist_ok=True)
    c = load(res, args.cut)
    print(f"{len(c):,} copias, {c.run.nunique():,} corridas, {c.case_id.nunique()} casos\n")
    for fn, name in ((t1, "T1 deteccion por sonda"), (t2, "T2 la mezcla"), (t3, "T3 por caso")):
        print(f"=== {name} ===")
        print(fn(c, res, od, args.cut).to_string(), "\n")
    print(f"-> {od.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()

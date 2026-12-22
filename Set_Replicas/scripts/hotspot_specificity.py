#!/usr/bin/env python3
"""¿Cuando un grupo de la sonda cae sobre una interaccion del ligando, es del tipo correcto mas
de lo esperado al azar?

Interacciones reales: results/interactions/crystal_interactions.csv (paso 5), deduplicadas y
traducidas al tipo de sonda (silc_boltz.interactions.probe_type), como en el paso 7. Cada
(posicion del ligando, tipo) es un item; una posicion con varios tipos (un O aceptor y donor)
aporta varios items.

Grupos de la sonda: silc_boltz.probes.PROBE_SITES (o PROBE_SITES_EXTENDED con --sites
extended), muestra 0 de Boltz y QC del paso 4, igual que el paso 7.

Para cada grupo con algun item del caso a < match_distance (el grupo "esta sobre una
interaccion"):
  correct   alguno de esos items cercanos es de un tipo que el grupo representa
  exp       lo mismo si los items cercanos se sortearan entre todos los items del caso
            (hipergeometrica): 1 - C(N - M, n) / C(N, n), N = items del caso, M = items de los
            tipos del grupo, n = items cercanos
Grupos sin items cercanos no entran (no estan sobre ninguna interaccion).

Salidas (results/hotspots[_extended]/):
  specificity_sites.csv.gz   una fila por grupo de sonda sobre una interaccion
  specificity_summary.csv    correcto observado vs esperado por conc x sonda x bolsillo x grupo
"""
import argparse
import contextlib
import importlib.util
import io
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from silc_boltz.config import load_config  # noqa: E402
from silc_boltz.interactions import dedupe, probe_type  # noqa: E402
from silc_boltz.probes import PROBE_SITES_EXTENDED  # noqa: E402

_spec = importlib.util.spec_from_file_location("step7", HERE / "07_probe_hotspots.py")
step7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step7)


def site_rows(sites, items, dist):
    rows = []
    for case_id, sg in sites.groupby("case_id"):
        it = items.get(case_id)
        if it is None or it.empty:
            continue
        d = cdist(sg[["x", "y", "z"]].to_numpy(), it[["X", "Y", "Z"]].to_numpy())
        N = len(it)
        for (_, s), near in zip(sg.iterrows(), d < dist):
            n = int(near.sum())
            if not n:
                continue
            types = set(s.types)
            M = int(it.ptype.isin(types).sum())
            rows.append(dict(run=s.run, probe_chain=s.probe_chain, case_id=case_id, probe=s.probe, conc=s.conc,
                             pocket=s.pocket, group=s.group, n_near=n, n_items=N, n_items_type=M,
                             correct=bool(it.ptype[near].isin(types).any()),
                             exp=1 - comb(N - M, n) / comb(N, n)))
    return pd.DataFrame(rows)


def summarize(df, keys):
    rows = []
    for k, g in df.groupby(keys, observed=True):
        k = k if isinstance(k, tuple) else (k,)
        obs, exp = g.correct.astype(float), g.exp
        sd = np.sqrt((exp * (1 - exp)).sum())
        rows.append(dict(zip(keys, k), n_sites=len(g), n_cases=g.case_id.nunique(),
                         correct_obs=100 * obs.mean(), correct_exp=100 * exp.mean(),
                         enrichment=obs.mean() / exp.mean() if exp.mean() else np.nan,
                         z=(obs.sum() - exp.sum()) / sd if sd else np.nan))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--sites", choices=["reference", "extended"], default="reference")
    ap.add_argument("--cutoff", type=float, default=2.5, help="copia 'sobre el ligando' (A)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.sites == "extended":
        step7.PROBE_SITES = PROBE_SITES_EXTENDED
    res = cfg["results_dir"]
    out = res / ("hotspots" if args.sites == "reference" else "hotspots_extended")
    out.mkdir(parents=True, exist_ok=True)
    dist = cfg["match_distance"]

    with contextlib.redirect_stdout(io.StringIO()):
        runs, _ = step7.step4.load(cfg)
    real = pd.read_csv(res / "interactions" / "crystal_interactions.csv")
    real = dedupe(real[real.case_id.isin(runs.case_id) & real.Interaction.eq("Yes")])
    real["ptype"] = real.apply(probe_type, axis=1)
    real = real.dropna(subset=["ptype", "X", "Y", "Z"])
    real["pos"] = [f"{x:.2f},{y:.2f},{z:.2f}" for x, y, z in zip(real.X, real.Y, real.Z)]
    items = {c: g.drop_duplicates(["pos", "ptype"]) for c, g in real.groupby("case_id")}

    atoms = pd.read_csv(res / "probe_atoms.csv.gz").merge(runs[["run", "model"]], on=["run", "model"])
    sites = step7.probe_sites(atoms, runs)
    df = site_rows(sites, items, dist)
    copies = pd.read_csv(res / "probe_copies.csv", usecols=["run", "model", "probe_chain", "min_dist"])
    df = df.merge(copies[copies.model.isin(runs.model.unique())].drop(columns="model"), on=["run", "probe_chain"])
    df["on_ligand"] = df.min_dist <= args.cutoff
    df.to_csv(out / "specificity_sites.csv.gz", index=False, float_format="%.4f")

    d = df.assign(probe_all="all", pocket_all="all", group_all="all")
    parts = []
    for probe, group in (("probe", "group"), ("probe", "group_all"), ("probe_all", "group_all")):
        for pocket in ("pocket", "pocket_all"):
            s = summarize(d, ["conc", probe, group, pocket])
            parts.append(s.rename(columns={probe: "probe", group: "group", pocket: "pocket"}))
    summ = pd.concat(parts, ignore_index=True).drop_duplicates()  # sin clasificacion, pocket ya es "all"
    summ.to_csv(out / "specificity_summary.csv", index=False, float_format="%.3f")

    show = summ[(summ.pocket == "all") & (summ.group == "all")]
    print(f"grupos de sonda sobre alguna interaccion: {len(df)}")
    print(show.pivot_table(index="probe", columns="conc", values=["correct_obs", "correct_exp", "enrichment"])
          .round(2).to_string())
    print(f"-> {out}")


if __name__ == "__main__":
    main()

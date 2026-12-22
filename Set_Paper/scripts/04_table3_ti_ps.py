#!/usr/bin/env python3
"""Tabla 3 del paper rehecha con la clasificacion nueva (Dic).

%TI y %PS por sonda y tipo de bolsillo, 1 copia, definicion extendida de grupos de sonda,
apo + holo agrupados (conteos sumados: encontradas / capacidad y grupos correctos / grupos,
no promedio de porcentajes). Mismo criterio que
Set_Replicas/scripts/summary_tables.py:ti_ps_pooled_table() -> t17b_ti_ps_by_pocket_pooled,
que es la fuente de la Table 3 publicada; lo unico que cambia es la clasificacion.

La clase de bolsillo viene en los CSV por caso del paso 7, asi que se reasigna por case_id:
  ti_pairs.csv           %TI: n_pos, capacity, n_found_eff por caso x sonda
  matches_sites.csv.gz   %PS: un grupo de sonda por fila, columna 'correct'

  python scripts/04_table3_ti_ps.py          # clasificacion nueva
  python scripts/04_table3_ti_ps.py --old    # control: reproduce la tabla publicada

Salidas (Set_Paper/results_paper/):
  table3_ti_ps_by_pocket.csv / .png
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

PAPER = Path(__file__).resolve().parents[1]
REPL = PAPER.parent / "Set_Replicas"
sys.path.insert(0, str(REPL / "src"))
from silc_boltz.tables import draw_table  # noqa: E402

NEW_CLS = PAPER / "clasification" / "resumen_sistemas_clasificacion_Dic.csv"
OLD_CLS = REPL / "clasification" / "resumen_sistemas_clasificacion(2).csv"
POCKETS = ["rigid", "flexible", "cryptic"]
LABELS = {"rigid": "Rigid", "flexible": "Flexible", "cryptic": "Cryptic", "all": "All"}
MIN_POS = 20          # igual que summary_tables.MIN_POS
OUT = PAPER / "results_paper"
DEF = "hotspots_extended"


def load(s):
    base = REPL / f"results_{s}" / DEF / "x1"
    pairs = pd.read_csv(base / "ti_pairs.csv").drop(columns=["pocket"])
    sites = pd.read_csv(base / "matches_sites.csv.gz",
                        usecols=["case_id", "probe", "conc", "correct"])
    return pairs, sites


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", action="store_true", help="control: clasificacion vieja")
    args = ap.parse_args()

    cls = (pd.read_csv(OLD_CLS if args.old else NEW_CLS, usecols=["system", "classification"])
           .rename(columns={"system": "case_id", "classification": "pocket"}))

    pairs = pd.concat([load(s)[0] for s in ("apo", "holo")]).merge(cls, on="case_id")
    sites = pd.concat([load(s)[1] for s in ("apo", "holo")]).merge(cls, on="case_id")
    pairs = pairs[pairs.pocket.isin(POCKETS)]
    sites = sites[sites.pocket.isin(POCKETS)]

    rows = []
    probes = sorted(pairs.probe.unique())
    for probe in probes + ["all"]:
        for pk in POCKETS + ["all"]:
            t = pairs[((pairs.probe == probe) | (probe == "all")) & ((pairs.pocket == pk) | (pk == "all"))]
            s = sites[((sites.probe == probe) | (probe == "all")) & ((sites.pocket == pk) | (pk == "all"))]
            rows.append(dict(probe=probe, pocket=pk,
                             n_found_eff=int(t.n_found_eff.sum()), capacity=int(t.capacity.sum()),
                             n_pos=int(t.n_pos.sum()),
                             n_sites_correct=int(s.correct.sum()), n_sites=len(s),
                             TI=100 * t.n_found_eff.sum() / t.capacity.sum() if t.capacity.sum() else float("nan"),
                             PS=100 * s.correct.sum() / len(s) if len(s) else float("nan")))
    g = pd.DataFrame(rows)

    order = (g[(g.pocket == "all") & (g.probe != "all")].sort_values("TI", ascending=False).probe.tolist())
    order += ["all"]
    tab = {}
    for probe in order:
        lab = "All probes" if probe == "all" else probe.capitalize()
        tab[lab] = {}
        for pk in POCKETS + ["all"]:
            r = g[(g.probe == probe) & (g.pocket == pk)].iloc[0]
            tab[lab][(LABELS[pk], "%TI")] = "–" if r.n_pos < MIN_POS else f"{r.TI:.1f}"
            tab[lab][(LABELS[pk], "%PS")] = f"{r.PS:.1f}"
    fmt = pd.DataFrame(tab).T
    shown = fmt.copy()
    shown.columns = [c[1] for c in fmt.columns]
    shown.index.name = "Probe"

    print("CLASIFICACION " + ("VIEJA (control)" if args.old else "NUEVA"))
    print(shown.to_string())
    if args.old:
        return

    OUT.mkdir(exist_ok=True)
    g.to_csv(OUT / "table3_ti_ps_by_pocket.csv", index=False, float_format="%.2f")
    note = ("%TI: crystal interaction positions with a probe group of the matching type < 1.5 Å away, over the "
            "positions the probe copies\ncould cover. %PS: % of probe groups lying on an interaction of their type. "
            "Boltz sample 0; 1 probe copy; extended probe groups.\nApo and holo pooled (counts summed).")
    draw_table(shown, "Crystal-ligand interactions reproduced by the probes (%TI and %PS), by pocket type",
               OUT / "table3_ti_ps_by_pocket.png", note=note, bold_last_col=False,
               first_col_w=1.8, col_w=0.8,
               col_groups=[(LABELS[p], 2) for p in POCKETS + ["all"]])
    print(f"\n{OUT}/table3_ti_ps_by_pocket.png")


if __name__ == "__main__":
    main()

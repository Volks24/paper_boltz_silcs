#!/usr/bin/env python3
"""Especificidad quimica de la ubicacion de las sondas, rehecha con la clasificacion nueva (Dic).

Table S9 del SI enviado (era Table 4 del cuerpo). Observado vs azar (hipergeometrica) y
enriquecimiento, por sonda y tipo de bolsillo, 1 copia, pares caso-sonda comunes a 1/3/5,
apo + holo. Mismo criterio que
Set_Replicas/scripts/summary_tables.py:specificity_common_tables() -> t30_chemical_specificity_pocket,
fuente de la Table 4 publicada; lo unico que cambia es la clasificacion.

Tambien recalcula los numeros sueltos que cita el texto:
  - global observado / azar / enriquecimiento
  - control: grupos de sonda en el bolsillo que NO caen sobre el ligando

  python scripts/05_spec_table.py          # clasificacion nueva
  python scripts/05_spec_table.py --old    # control: reproduce la tabla publicada

Salidas (Set_Paper/results_paper/):
  tableS_chemical_specificity.csv / .png
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

PAPER = Path(__file__).resolve().parents[1]
REPL = PAPER.parent / "Set_Replicas"
sys.path.insert(0, str(REPL / "src"))
sys.path.insert(0, str(REPL / "scripts"))
from silc_boltz.tables import draw_table  # noqa: E402

NEW_CLS = PAPER / "clasification" / "resumen_sistemas_clasificacion_Dic.csv"
OLD_CLS = REPL / "clasification" / "resumen_sistemas_clasificacion(2).csv"
POCKETS = ["rigid", "flexible", "cryptic"]
LABELS = {"rigid": "Rigid", "flexible": "Flexible", "cryptic": "Cryptic", "all": "All"}
MIN_N = 20            # igual que summary_tables.MIN_N: menos grupos -> marcado con *
OUT = PAPER / "results_paper"


def qc_runs(s, qc):
    """Predicciones que pasan el QC (sample 0), sin filtrar por clase."""
    res = REPL / f"results_{s}"
    runs = pd.read_csv(res / "probe_runs.csv")
    sites = pd.read_csv(res / "reference_sites.csv")
    good = set(sites.loc[sites.lig_match.isin(qc["lig_match_ok"]), "case_id"])
    return runs[runs.status.eq("ok") & runs.case_id.isin(good) & (runs.align_rmsd <= qc["max_align_rmsd"])
                & (runs.seq_identity >= qc["min_seq_identity"]) & (runs.model == 0)].copy()


def sites_common(cls):
    """specificity_sites de los pares comunes a 1/3/5, con la clase reasignada por case_id."""
    qc = yaml.safe_load(open(REPL / "config" / "apo.yaml"))["qc"]
    ok = set(cls.loc[cls.pocket.isin(POCKETS), "case_id"])
    out = []
    for s in ("apo", "holo"):
        r = qc_runs(s, qc)
        r = r[r.case_id.isin(ok)]
        common = set.intersection(*[set(zip(g.case_id, g.probe)) for _, g in r.groupby("conc")])
        r = r[[k in common for k in zip(r.case_id, r.probe)]]
        d = pd.read_csv(REPL / f"results_{s}" / "hotspots_extended" / "specificity_sites.csv.gz")
        out.append(d[d.run.isin(r.run)].assign(set=s))
    d = pd.concat(out, ignore_index=True).drop(columns=["pocket"])
    return d.merge(cls, on="case_id")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", action="store_true", help="control: clasificacion vieja")
    args = ap.parse_args()

    cls = (pd.read_csv(OLD_CLS if args.old else NEW_CLS, usecols=["system", "classification"])
           .rename(columns={"system": "case_id", "classification": "pocket"}))
    d = sites_common(cls)
    d = d[d.pocket.isin(POCKETS)]
    one = d[d.conc == 1]
    on = one[one.on_ligand]

    order = (on.groupby("probe").correct.mean().sort_values(ascending=False).index.tolist())
    rows, csv = {}, []
    for probe in order + ["all"]:
        lab = "All probes" if probe == "all" else probe.capitalize()
        rows[lab] = {}
        for pk in POCKETS + ["all"]:
            g = on[((on.probe == probe) | (probe == "all")) & ((on.pocket == pk) | (pk == "all"))]
            o, e = 100 * g.correct.mean(), 100 * g.exp.mean()
            rows[lab][(LABELS[pk], "Obs / random (%)")] = f"{o:.0f} / {e:.0f}"
            rows[lab][(LABELS[pk], "Enrich.")] = f"{o / e:.2f}×" + ("*" if len(g) < MIN_N else "")
            csv.append(dict(probe=probe, pocket=pk, n=len(g), obs=o, exp=e, enrichment=o / e))
    fmt = pd.DataFrame(rows).T
    shown = fmt.copy()
    shown.columns = [c[1] for c in fmt.columns]
    shown.index.name = "Probe"

    print("CLASIFICACION " + ("VIEJA (control)" if args.old else "NUEVA"))
    print(shown.to_string())
    o, e = 100 * on.correct.mean(), 100 * on.exp.mean()
    print(f"\nGLOBAL (1 copia, sobre el ligando): n={len(on)}  obs={o:.1f}  azar={e:.1f}  enr={o / e:.2f}x")
    off = one[~one.on_ligand]
    if len(off):
        oo, ee = 100 * off.correct.mean(), 100 * off.exp.mean()
        print(f"CONTROL (en el bolsillo, fuera del ligando): n={len(off)}  obs={oo:.1f}  azar={ee:.1f}  enr={oo / ee:.2f}x")
    if args.old:
        return

    OUT.mkdir(exist_ok=True)
    pd.DataFrame(csv).to_csv(OUT / "tableS_chemical_specificity.csv", index=False, float_format="%.3f")
    note = ("Probe functional groups within 1.5 Å of a crystal-ligand interaction position. Obs: % lying on an "
            "interaction of a type\nthe group represents. Random: same, with the types of the nearby positions drawn "
            "from all interaction positions of that\nligand (hypergeometric). Enrichment = obs / random. Boltz sample 0; "
            f"1 probe copy; case–probe pairs common to 1, 3 and 5\ncopies; apo and holo pooled. * fewer than {MIN_N} groups.")
    draw_table(shown, "Chemical specificity of probe placement, by probe and pocket type",
               OUT / "tableS_chemical_specificity.png", note=note, bold_last_col=False,
               first_col_w=1.9, col_w=1.15,
               col_groups=[(LABELS[p], 2) for p in POCKETS + ["all"]])
    print(f"\n{OUT}/tableS_chemical_specificity.png")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Solapamiento sonda-ligando a nivel de residuo, rehecho con la clasificacion nueva (Dic).

Era la Table 5 del cuerpo (nunca insertada en el documento). Para cada copia de sonda sobre el
ligando se miran los residuos de la proteina que toca y cuantos de esos residuos interactuan
con el ligando del cristal, contra lo esperado al azar (hipergeometrica).

Mismo criterio que Set_Replicas/scripts/summary_tables.py:residue_overlap_tables() -> t32;
lo unico que cambia es la clasificacion. Dos definiciones del bolsillo de referencia:
todos los residuos a <= 7 A del ligando (residues/) y solo la primera capa a <= 4.5 A.

Tambien calcula el CONTROL que cita el texto: copias que estan en el bolsillo pero NO sobre
el ligando (on_ligand = False), que deberian comportarse como el azar.

  python scripts/06_residue_overlap.py          # clasificacion nueva
  python scripts/06_residue_overlap.py --old    # control: reproduce la tabla publicada

Salidas (Set_Paper/results_paper/): tableS_residue_overlap.csv / .png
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
LABELS = {"rigid": "Rigid", "flexible": "Flexible", "cryptic": "Cryptic", "all": "All pockets"}
# (carpeta, rotulo largo, rotulo corto)
RES_DIRS = [("residues", "Pocket (≤ 7 Å)", "≤ 7 Å"),
            ("residues_shell4.5A", "First shell (≤ 4.5 Å)", "≤ 4.5 Å")]
OUT = PAPER / "results_paper"


def copies(d, cls, on_ligand=True):
    x = pd.concat([pd.read_csv(REPL / f"results_{s}" / d / "copy_residues.csv").assign(set=s)
                   for s in ("apo", "holo")]).drop(columns=["pocket"])
    x = x.merge(cls, on="case_id")
    return x[(x.conc == 1) & (x.on_ligand == on_ligand) & x.pocket.isin(POCKETS)]


def stats(g):
    return dict(n=len(g), touch=100 * g.touches_L.mean(), touch_exp=100 * g.exp_touch.mean(),
                prec=100 * g.n_PL.sum() / g.n_P.sum(), prec_exp=100 * g.exp_precision.mean(),
                recall=100 * g.recall.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", action="store_true", help="control: clasificacion vieja")
    args = ap.parse_args()

    cls = (pd.read_csv(OLD_CLS if args.old else NEW_CLS, usecols=["system", "classification"])
           .rename(columns={"system": "case_id", "classification": "pocket"}))
    data = {d: copies(d, cls) for d, _, _ in RES_DIRS}

    rows, csv = {}, {}
    for pk in POCKETS + ["all"]:
        row, crow = {}, {}
        for i, (d, glab, _) in enumerate(RES_DIRS):
            g = data[d]
            g = g if pk == "all" else g[g.pocket == pk]
            c = stats(g)
            if i == 0:
                row["Copies (n)"] = f"{c['n']:,}"
            row[(glab, "Touching L (%)")] = f"{c['touch']:.1f} / {c['touch_exp']:.1f}"
            row[(glab, "Precision (%)")] = f"{c['prec']:.1f} / {c['prec_exp']:.1f}"
            row[(glab, "Enrichment")] = f"{c['prec'] / c['prec_exp']:.2f}×"
            crow.update({f"{d}_{k}": v for k, v in c.items()})
            crow[f"{d}_enrichment"] = c["prec"] / c["prec_exp"]
        g0 = data[RES_DIRS[0][0]]
        row["Recall (%)"] = f"{stats(g0 if pk == 'all' else g0[g0.pocket == pk])['recall']:.1f}"
        rows[LABELS[pk]], csv[LABELS[pk]] = row, crow
    show = pd.DataFrame(rows).T
    show.columns = [c if isinstance(c, str) else c[1] for c in show.columns]
    show.index.name = "Pocket type"

    print("CLASIFICACION " + ("VIEJA (control)" if args.old else "NUEVA"))
    print(show.to_string())

    # control: copias en el bolsillo pero no sobre el ligando
    off = copies("residues", cls, on_ligand=False)
    c = stats(off)
    print(f"\nCONTROL (en el bolsillo, fuera del ligando, ≤ 7 Å): n={c['n']:,}  "
          f"precision={c['prec']:.1f}  azar={c['prec_exp']:.1f}  enr={c['prec'] / c['prec_exp']:.2f}x")
    if args.old:
        return

    OUT.mkdir(exist_ok=True)
    pd.DataFrame(csv).T.to_csv(OUT / "tableS_residue_overlap.csv", float_format="%.3f")
    note = ("Probe copies on the crystal ligand (heavy atom ≤ 2.5 Å), Boltz sample 0, one probe copy. Touching L: "
            "% of copies\ntouching at least one residue that interacts with the ligand. Precision: % of the residues a "
            "copy touches that interact with\nthe ligand. Random: same quantity when the residues are drawn from the "
            "reference pocket (hypergeometric).\nEnrichment = precision / random. Recall: % of the ligand's residues "
            "touched by the copy. Apo and holo pooled.")
    draw_table(show, "Protein residues contacted by the probe vs residues used by the crystal ligand",
               OUT / "tableS_residue_overlap.png", note=note, bold_last_col=False,
               first_col_w=1.6, col_w=[1.0, 1.5, 1.45, 1.1, 1.5, 1.45, 1.1, 1.05],
               col_groups=[("", 1)] + [(g, 3) for _, g, _ in RES_DIRS] + [("", 1)])
    print(f"\n{OUT}/tableS_residue_overlap.png")


if __name__ == "__main__":
    main()

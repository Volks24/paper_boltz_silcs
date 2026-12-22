#!/usr/bin/env python3
"""Tabla unificada: el MD de solvente mixto y AISM (Boltz) buscando el mismo sitio criptico.

Una sola tabla con los 28 casos de Set_Dinamicas y, para cada metodo, en cuantos encuentra
el sitio real (el ligando del cristal holo superpuesto sobre la proteina minimizada):

  MD de solvente mixto  el sitio cae a <= radius A del centro de alguno de los N bolsillos
                        mejor rankeados de pockets.csv (N = 1, 2, 3, 5, 10, todos)
  AISM (Boltz)          la sonda queda a <= cut A de un atomo pesado del ligando

Los dos metodos no son equivalentes: el MD entrega una LISTA rankeada y AISM una sola
posicion, asi que las filas del MD se leen como "cuantos bolsillos hay que mirar".

  python scripts/md_pockets_table.py
  python scripts/md_pockets_table.py --radius 5 --cut 2.5

Necesita results_dinamicas/md_pockets.csv (scripts/md_pockets_compare.py).
Salida: results_paper/dinamicas/t4_md_vs_aism.{png,csv}
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from silc_boltz.config import load_config  # noqa: E402
from silc_boltz.tables import draw_table  # noqa: E402

NS = [1, 2, 3, 5, 10]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config" / "dinamicas.yaml"))
    ap.add_argument("--out-dir", default="results_paper/dinamicas")
    ap.add_argument("--radius", type=float, default=7.0,
                    help="radio alrededor del centro del bolsillo que cuenta como 'lo contiene' (A)")
    ap.add_argument("--cut", type=float, default=2.5, help="umbral de acierto sonda-ligando (A)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    res = cfg["results_dir"]
    det = pd.read_csv(res / "md_pockets.csv")
    if "d_center_lig" not in det:
        sys.exit("md_pockets.csv no tiene el sitio real; corre scripts/md_pockets_compare.py")
    det = det[det.model == 0]
    cases = sorted(det.apo.unique())
    n = len(cases)

    # MD: el mejor rank cuyo centro queda a <= radius del ligando
    best = det[det.d_center_lig <= args.radius].groupby("apo").pocket_rank.min().reindex(cases)
    rows = [(f"   · mirando los {k} mejores" if k > 1 else "   · solo el mejor (top-1)",
             int((best <= k).sum())) for k in NS]
    rows.append(("   · mirando todos los bolsillos", int(best.notna().sum())))

    # AISM: una copia de sonda, muestra 0
    cop = pd.read_csv(res / "probe_copies.csv")
    rr = pd.read_csv(res / "probe_runs.csv", usecols=["run", "model", "status", "probe"])
    idx = pd.read_csv(res / "index.csv", usecols=["run", "model", "apo", "apo_chain"])
    c = cop.merge(rr, on=["run", "model"]).merge(idx, on=["run", "model"])
    c = c[(c.status == "ok") & (c.apo_chain == "A") & (c.model == 0) & c.apo.isin(cases)]
    aism = []
    for lab, probe in (("   · acetate, 1 copy", "acetate"), ("   · phenol, 1 copy", "phenol"),
                       ("   · phenol + acetate (mixture)", "phenolacetate")):
        g = c[c.probe == probe].groupby("apo").min_dist.min().reindex(cases)
        aism.append((lab, int((g <= args.cut).sum())))

    labels = [f"Mixed-solvent MD — how many ranked pockets you must inspect", *[r[0] for r in rows],
              "AISM (Boltz) — one probe copy, one prediction", *[a[0] for a in aism]]
    # los rotulos del MD van en ingles en la tabla final
    en = {"   · solo el mejor (top-1)": "   · the top-ranked pocket only",
          **{f"   · mirando los {k} mejores": f"   · the top {k}" for k in NS},
          "   · mirando todos los bolsillos": "   · all of them"}
    labels = [en.get(x, x) for x in labels]
    counts = [None, *[r[1] for r in rows], None, *[a[1] for a in aism]]

    df = pd.DataFrame({"Cases": counts}, index=labels)
    df["%"] = [None if v is None else 100 * v / n for v in counts]
    df.index.name = "Method"
    od = ROOT / args.out_dir
    od.mkdir(parents=True, exist_ok=True)
    df.to_csv(od / "t4_md_vs_aism.csv", float_format="%.1f")

    show = pd.DataFrame({
        "Cases": ["" if v is None else f"{v} / {n}" for v in counts],
        "%": ["" if v is None else f"{100 * v / n:.1f} %" for v in counts]}, index=labels)
    show.index.name = "Method"
    draw_table(show, "Finding the cryptic site: mixed-solvent MD vs AISM — Set Dinamicas",
               od / "t4_md_vs_aism.png", bold_last_col=False, first_col_w=4.6, col_w=1.15,
               note=f"The {n} cryptic apo/holo pairs. The true site is the holo crystal ligand "
                    f"superposed on the\nminimized MD protein by Cα (median RMSD 0.59 Å, identity "
                    f"1.000).\nMD: found if a ligand heavy atom lies within {args.radius:g} Å of the "
                    f"centre of one of the N\ntop-ranked pockets of pockets.csv (11–46 pockets per "
                    f"system, median 27).\nAISM: found if a probe heavy atom lies within {args.cut:g} Å "
                    f"of a ligand heavy atom,\nwith one probe copy and Boltz sample 0.\nThe two outputs "
                    f"differ in kind — the MD returns a ranked list, AISM a single\nplacement — so the "
                    f"MD rows read as how far down the list one must look.")
    print(show.to_string(), "\n")
    print(f"-> {od.relative_to(ROOT)}/t4_md_vs_aism.png")


if __name__ == "__main__":
    main()

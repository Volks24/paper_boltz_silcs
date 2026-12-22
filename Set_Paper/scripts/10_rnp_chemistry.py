#!/usr/bin/env python3
"""Runs N' Poses: la quimica de la ubicacion de las sondas, por similitud con el entrenamiento.

La seccion de generalizacion del paper solo mide si la sonda ENCUENTRA el bolsillo. Esto mide
si, una vez ahi, la pone bien, que es la otra mitad de la tesis. Dos metricas por bin:

  Especificidad quimica   de los grupos de sonda que caen sobre una interaccion del ligando,
                          % que son del tipo correcto, contra el azar (hipergeometrica).
                          Igual que 05_spec_table.py pero agrupando por similitud.

  Residuos                de las copias que quedaron sobre el ligando, % que tocan algun
                          residuo que interactua con el ligando, y enriquecimiento de la
                          precision contra el azar. Igual que 06_residue_overlap.py.

La reclasificacion de Diciembre NO interviene: aca los grupos son de similitud con el
entrenamiento de Boltz-2, no tipos de bolsillo.

  python scripts/10_rnp_chemistry.py           # sin el bin > 90, como la figura
  python scripts/10_rnp_chemistry.py --old     # control: reproduce t19 y t16 publicadas

Salidas (Set_Paper/results_paper/): tableS_rnp_chemistry.csv / .png
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

PAPER = Path(__file__).resolve().parents[1]
REPL = PAPER.parent / "Set_Replicas"
RES = REPL / "results_rnp"
CLS = REPL / "config" / "rnp_similarity_classes.csv"

GROUPS = ["sim00_40", "sim40_70", "sim70_90", "sim90_100", "train"]
GLAB = {"sim00_40": "< 40", "sim40_70": "40–70", "sim70_90": "70–90",
        "sim90_100": "> 90", "train": "In training", "all": "All"}
OUT = PAPER / "results_paper"


def groups():
    return (pd.read_csv(CLS, usecols=["system", "classification"])
            .rename(columns={"system": "case_id", "classification": "group"}))


def qc_runs():
    qc = yaml.safe_load(open(REPL / "config" / "rnp.yaml"))["qc"]
    r = pd.read_csv(RES / "probe_runs.csv", low_memory=False)
    st = pd.read_csv(RES / "reference_sites.csv")
    good = set(st.loc[st.lig_match.isin(qc["lig_match_ok"]), "case_id"])
    return r[r.status.eq("ok") & r.case_id.isin(good) & (r.align_rmsd <= qc["max_align_rmsd"])
             & (r.seq_identity >= qc["min_seq_identity"]) & (r.model == 0)].copy()


def spec(g):
    d = pd.read_csv(RES / "hotspots_extended" / "specificity_sites.csv.gz")
    d = d[d.run.isin(set(qc_runs().run))]
    d = d.drop(columns=[c for c in ("pocket", "group") if c in d.columns]).merge(g, on="case_id")
    return d[d.on_ligand]


def residues(g, d="residues", on_ligand=True):
    x = pd.read_csv(RES / d / "copy_residues.csv")
    x = x.drop(columns=[c for c in ("pocket", "group") if c in x.columns]).merge(g, on="case_id")
    # copias sin ningun residuo tocado no tienen precision; probe_residues.py las descarta
    return x[(x.on_ligand == on_ligand)].dropna(subset=["precision"])


def prec(t):
    """Precision observada y esperada, promediadas por copia (definicion de probe_residues.py,
    que es la de la t16 de Runs N' Poses; la t32 del set principal usa la version agrupada)."""
    return 100 * t.precision.mean(), 100 * t.exp_precision.mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", action="store_true", help="control: reproduce t19 y t16")
    args = ap.parse_args()

    keep = GROUPS if args.old else [x for x in GROUPS if x != "sim90_100"]
    g = groups()
    sp, re7, re45 = spec(g), residues(g), residues(g, "residues_shell4.5A")
    off = residues(g, "residues_shell4.5A", on_ligand=False)   # control, misma capa que la t16
    # 'All' tiene que sumar solo los bins mostrados
    sp, re7, re45, off = (t[t.group.isin(keep)] for t in (sp, re7, re45, off))

    rows, csv = {}, {}
    for k in keep + ["all"]:
        sel = (lambda t: t if k == "all" else t[t.group == k])
        s, r7, r45, o = sel(sp), sel(re7), sel(re45), sel(off)
        so, se = 100 * s.correct.mean(), 100 * s.exp.mean()
        p7, e7 = prec(r7)
        p45, e45 = prec(r45)
        po, eo = prec(o)
        rows[GLAB[k]] = {
            "Groups (n)": f"{len(s):,}",
            "Correct type (obs / rand)": f"{so:.0f} / {se:.0f}",
            "Chem. enrichment": f"{so / se:.2f}×",
            "Copies (n)": f"{len(r7):,}",
            "Touching L (%)": f"{100 * r7.touches_L.mean():.1f} / {100 * r7.exp_touch.mean():.1f}",
            "Res. enr. ≤ 7 Å": f"{p7 / e7:.2f}×",
            "Res. enr. ≤ 4.5 Å": f"{p45 / e45:.2f}×",
            "Off-ligand control": f"{po / eo:.2f}×",
        }
        csv[GLAB[k]] = dict(n_groups=len(s), spec_obs=so, spec_exp=se, spec_enrichment=so / se,
                            n_copies=len(r7), touch=100 * r7.touches_L.mean(),
                            touch_exp=100 * r7.exp_touch.mean(), res_enr_7=p7 / e7,
                            res_enr_45=p45 / e45, off_ligand_enr=po / eo,
                            recall=100 * r7.recall.mean())
    show = pd.DataFrame(rows).T
    show.index.name = "Similarity to training set"

    print("CONTROL (5 bins, contra t19 / t16)" if args.old else "SIN EL BIN > 90")
    print(show.to_string())
    if args.old:
        return

    OUT.mkdir(exist_ok=True)
    pd.DataFrame(csv).T.to_csv(OUT / "tableS_rnp_chemistry.csv", float_format="%.3f")
    sys.path.insert(0, str(REPL / "src"))
    from silc_boltz.tables import draw_table
    note = ("Runs N' Poses, Boltz-2 sample 0, one probe copy. Chemical specificity: probe functional groups within "
            "1.5 Å of a\ncrystal-ligand interaction position; obs = % lying on an interaction of a type the group "
            "represents, random = same with the\ntypes drawn from all interaction positions of that ligand "
            "(hypergeometric). Residues: probe copies on the ligand (heavy atom\n≤ 2.5 Å); Touching L = % of copies "
            "touching at least one ligand-interacting residue, obs / random; enrichment = precision over\nthe random "
            "expectation, for the pocket (≤ 7 Å) and the first shell (≤ 4.5 Å). Off-ligand control: copies in the "
            "pocket but not on\nthe ligand. In training: complexes released before 1 June 2023.")
    draw_table(show, "Chemistry of probe placement vs similarity to the Boltz-2 training set",
               OUT / "tableS_rnp_chemistry.png", note=note, bold_last_col=False,
               first_col_w=1.9, col_w=[0.95, 1.75, 1.2, 0.95, 1.5, 1.1, 1.15, 1.25])
    print(f"\n{OUT}/tableS_rnp_chemistry.png")


if __name__ == "__main__":
    main()

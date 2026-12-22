#!/usr/bin/env python3
"""Las tres tablas de AUC de confianza que el texto cita y que nunca se agregaron al SI.

La subseccion "Model confidence is a weak guide to probe placement" cita tres tablas de ROC
AUC que no existen en el documento. Aca se arman con los resultados que YA estan calculados
en Set_Replicas; no se recalcula nada. La clasificacion de bolsillos no interviene en este
analisis, asi que la reclasificacion de Diciembre no lo afecta.

Hay DOS preguntas distintas, y el paper las mezclaba:

  por copia        dentro de una prediccion, ¿la metrica ordena bien las copias, separando
                   las que cayeron sobre el ligando de las que no?  (n = copias)
  por prediccion   ¿la metrica dice si la prediccion encontro el sitio?  (n = predicciones)

Tablas:
  S15  las diez metricas, por numero de copias, con IC 95%, mas los clasificadores
       combinados.  Nivel de PREDICCION, subconjunto comun a 1/3/5 copias (n constante
       = 1831 predicciones, n_pos crece con las copias).
       Fuente: results_paper/parametros/joint_classifier_common.csv
  S16  las tres metricas que varian copia por copia, por sonda y numero de copias.
       Nivel de copia.  Fuente: results_paper/parametros/auc_by_probe.csv
  S17  las nueve metricas de prediccion, por numero de copias. Nivel de prediccion.
       Fuente: results_replicas/confidence/auc_by_conc.csv

  python scripts/12_confidence_auc.py

Salidas (Set_Paper/results_paper/): tableS15_auc_metrics.{csv,png}
                                    tableS16_auc_by_probe.{csv,png}
                                    tableS17_auc_per_prediction.{csv,png}
"""
import sys
from pathlib import Path

import pandas as pd

PAPER = Path(__file__).resolve().parents[1]
REPL = PAPER.parent / "Set_Replicas"
OLDTREE = PAPER.parent / "results_replicas"
sys.path.insert(0, str(REPL / "src"))
from silc_boltz.tables import draw_table  # noqa: E402

OUT = PAPER / "results_paper"
CONCS = [1, 3, 5]
# orden de lectura: de mas a menos discriminante con una copia
ORDER = ["complex ipLDDT", "probe pLDDT", "confidence score", "probe chain ipTM", "ipTM",
         "probe interface PAE", "complex pLDDT", "pTM", "complex iPDE", "complex PDE"]
PROBES = ["acetate", "acetamide", "acetonitrile", "ethanol", "isopropanol", "phenol",
          "benzene", "methylammonium"]


def s15():
    d = pd.read_csv(REPL / "results_paper" / "parametros" / "joint_classifier_common.csv")
    d = d[d.probe.eq("all")]
    n = {c: (int(d[d.conc.eq(c)].n.iloc[0]), int(d[d.conc.eq(c)].n_pos.iloc[0])) for c in CONCS}
    rows, csv = {}, {}
    names = [m for m in ORDER if m in set(d.model)] + ["Top 5 combined", "All metrics combined"]
    for m in names:
        row, crow = {}, {}
        for c in CONCS:
            x = d[d.conc.eq(c) & d.model.eq(m)]
            if not len(x):
                row[f"{c} cop."] = "–"
                continue
            r = x.iloc[0]
            row[f"{c} cop."] = f"{r.auc:.2f} [{r.ci_lo:.2f}–{r.ci_hi:.2f}]"
            crow[f"auc_{c}"], crow[f"lo_{c}"], crow[f"hi_{c}"] = r.auc, r.ci_lo, r.ci_hi
        rows[m], csv[m] = row, crow
    show = pd.DataFrame(rows).T
    show.index.name = "Confidence metric"
    note = ("Copy level: each probe copy is one observation, labelled by whether it lies on the crystal ligand "
            "(heavy atom\n≤ 2.5 Å). ROC AUC with 95 % confidence interval; 0.5 is no discrimination. Whole-structure "
            "metrics (pTM, ipTM,\ncomplex pLDDT/PDE, confidence score) take the same value for every copy of a "
            "prediction, so they can only rank\ncopies through the predictions they belong to. The combined rows are "
            "logistic-regression classifiers over the\nmetrics listed. Cases common to 1, 3 and 5 copies; Boltz-2 "
            "sample 0; apo and holo pooled. n = "
            + ", ".join(f"{n[c][0]:,} copies ({n[c][1]:,} on the ligand) at {c}" for c in CONCS) + ".")
    return show, pd.DataFrame(csv).T, note


def s16():
    d = pd.read_csv(REPL / "results_paper" / "parametros" / "auc_by_probe.csv")
    lab = {"pLDDT": "probe pLDDT", "PAE": "probe interface PAE", "ipTM": "probe chain ipTM"}
    rows, csv = {}, {}
    for p in PROBES + ["all"]:
        row, crow = {}, {}
        for c in CONCS:
            for k in ("pLDDT", "PAE", "ipTM"):
                x = d[d.probe.eq(p) & d.conc.eq(c) & d.metric.eq(k)]
                row[(f"{c} copies", lab[k].replace("probe ", ""))] = f"{x.auc.iloc[0]:.2f}" if len(x) else "–"
                if len(x):
                    crow[f"{k}_{c}"] = x.auc.iloc[0]
        key = "All probes" if p == "all" else p.capitalize()
        rows[key], csv[key] = row, crow
    show = pd.DataFrame(rows).T
    show.columns = [c[1] for c in show.columns]
    show.index.name = "Probe"
    note = ("Copy level, the three metrics that differ from copy to copy within a prediction. ROC AUC for separating "
            "copies on\nthe crystal ligand (heavy atom ≤ 2.5 Å) from copies placed elsewhere; 0.5 is no "
            "discrimination. PAE is signed so that\nlower values count as higher confidence. One row per probe and "
            "the eight pooled; Boltz-2 sample 0; apo and holo\npooled. Discrimination improves with the number of "
            "copies, because there are more copies to rank against each other.")
    return show, pd.DataFrame(csv).T, note


def s17():
    d = pd.read_csv(OLDTREE / "confidence" / "auc_by_conc.csv")
    d = d[d.probe.eq("all")]
    rows, csv = {}, {}
    for m in [x for x in ORDER if x in set(d.label)]:
        row, crow = {}, {}
        for c in CONCS:
            x = d[d.conc.eq(c) & d.label.eq(m)]
            row[f"{c} cop."] = f"{x.auc.iloc[0]:.2f}" if len(x) else "–"
            if len(x):
                crow[f"auc_{c}"] = x.auc.iloc[0]
        rows[m], csv[m] = row, crow
    show = pd.DataFrame(rows).T
    show.index.name = "Confidence metric"
    note = ("Prediction level: each prediction is one observation, labelled by whether any of its probe copies lies "
            "on the\ncrystal ligand (heavy atom ≤ 2.5 Å). ROC AUC; 0.5 is no discrimination. This is the question a "
            "prospective user faces,\nand it is harder than ranking copies within a prediction (Tables S15 and S16): "
            "with one copy no metric reaches 0.66,\nand the whole-structure metrics lose discrimination as copies are "
            "added, because a prediction with more copies is\nmore likely to place one on the site for reasons the "
            "global score does not see. Boltz-2 sample 0; apo and holo pooled.")
    return show, pd.DataFrame(csv).T, note


def main():
    OUT.mkdir(exist_ok=True)
    jobs = [
        (s15, "tableS15_auc_metrics",
         "Discrimination of the Boltz-2 confidence metrics for deciding whether a prediction found the site",
         dict(first_col_w=2.0, col_w=[1.5, 1.5, 1.5])),
        (s16, "tableS16_auc_by_probe",
         "Discrimination of the copy-level confidence metrics, by probe and number of probe copies",
         dict(first_col_w=1.6, col_w=[0.85] * 9,
              col_groups=[("1 copy", 3), ("3 copies", 3), ("5 copies", 3)])),
        (s17, "tableS17_auc_per_prediction",
         "Discrimination of the confidence metrics per prediction, all cases",
         dict(first_col_w=2.0, col_w=[1.0, 1.0, 1.0])),
    ]
    for fn, stem, title, kw in jobs:
        show, csv, note = fn()
        print("=" * 100)
        print(f"{stem}\n{title}")
        print("=" * 100)
        print(show.to_string(), "\n")
        csv.to_csv(OUT / f"{stem}.csv", float_format="%.4f")
        draw_table(show, title, OUT / f"{stem}.png", note=note, bold_last_col=False, **kw)
        print(f"-> {OUT}/{stem}.png\n")


if __name__ == "__main__":
    main()

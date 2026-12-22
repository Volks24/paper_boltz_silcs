#!/usr/bin/env python3
"""Tabla del SI (seccion S8, Table S19): AUC por prediccion sobre TODOS los casos.

Misma pregunta que la tabla por prediccion de 21_tableS_confidence_auc.py --- dice la metrica
si la prediccion encontro el sitio? --- pero sin restringir a los pares caso-sonda corridos
con 1, 3 y 5 copias, y sin los clasificadores combinados. Al no exigir el set comun, el n
cambia con el numero de copias y las columnas no son comparables entre si; eso es justamente
lo que la tabla sirve para mostrar.

La version anterior de esta tabla venia del arbol viejo (results_replicas) y, ademas, no
aplicaba el filtro de clase de bolsillo (rigid / flexible / cryptic) que usa el resto del
paper. Aca se aplica.

Reusa de 21: load_config, el QC, PRED_METRICS y auc_ci (2 000 remuestreos, semilla fija).

  python scripts/22_tableS_auc_all_cases.py

Salida (Set_Paper/results_paper/):
  tableS_auc_all_cases.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parents[1]
REPL = PAPER.parent / "Set_Replicas"
sys.path.insert(0, str(PAPER / "scripts"))
sys.path.insert(0, str(REPL / "src"))

m21 = __import__("21_tableS_confidence_auc")
from silc_boltz.config import load_config  # noqa: E402

POCKETS, CONCS, CUT, SEED = m21.POCKETS, m21.CONCS, m21.CUT, m21.SEED
PRED_METRICS, auc_ci = m21.PRED_METRICS, m21.auc_ci
OUT = m21.OUT


def load_all():
    """Igual que m21.load() pero SIN el recorte al set comun, y solo las predicciones."""
    cls = (pd.read_csv(m21.NEW_CLS, usecols=["system", "classification"])
           .rename(columns={"system": "case_id", "classification": "pocket"}))
    runs = []
    for s in ("apo", "holo"):
        cfg = load_config(str(REPL / "config" / f"{s}.yaml"))
        res, qc = Path(cfg["results_dir"]), cfg["qc"]
        r = pd.read_csv(res / "probe_runs.csv", low_memory=False)
        sites = pd.read_csv(res / "reference_sites.csv")
        good = set(sites.loc[sites.lig_match.isin(qc["lig_match_ok"]), "case_id"])
        r = r[(r.model == 0) & r.status.eq("ok") & r.case_id.isin(good)
              & (r.align_rmsd <= qc["max_align_rmsd"])
              & (r.seq_identity >= qc["min_seq_identity"]) & r.conc.isin(CONCS)].copy()
        runs.append(r.assign(set=s))
    r = pd.concat(runs).merge(cls, on="case_id")
    r = r[r.pocket.isin(POCKETS)].copy()
    r["hit"] = r.best_min_dist <= CUT
    return r


def main():
    rng = np.random.default_rng(SEED)
    runs = load_all()
    print("TODOS LOS CASOS (sin set comun), pockets rigid/flexible/cryptic")
    for c in CONCS:
        g = runs[runs.conc == c]
        print(f"  {c} copia(s): {len(g):,} predicciones, {int(g.hit.sum()):,} aciertos "
              f"({100 * g.hit.mean():.1f} %), {g.drop_duplicates(['set','case_id']).shape[0]} casos")

    rows, csv = [], []
    for col, lab, sign in PRED_METRICS:
        row = {"Confidence metric": lab}
        for c in CONCS:
            g = runs[runs.conc == c]
            a, lo, hi, n, npos = auc_ci(g.hit.values, sign * g[col].values, rng)
            row[f"{c} cop."] = f"{a:.2f} [{lo:.2f}-{hi:.2f}]"
            csv.append(dict(metric=lab, conc=c, auc=a, lo=lo, hi=hi, n=n, n_pos=npos))
        rows.append(row)
    t = pd.DataFrame(rows).set_index("Confidence metric")
    print("\nPOR PREDICCION, TODOS LOS CASOS (ROC AUC [IC 95 %])")
    print(t.to_string())

    OUT.mkdir(exist_ok=True)
    pd.DataFrame(csv).to_csv(OUT / "tableS_auc_all_cases.csv", index=False, float_format="%.4f")
    print(f"\n{OUT}/tableS_auc_all_cases.csv")


if __name__ == "__main__":
    main()

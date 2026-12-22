#!/usr/bin/env python3
"""Tablas del SI (seccion S8): poder discriminante de las metricas de confianza de Boltz-2.

Rehace las dos tablas de AUC sobre el SET COMUN ACTUAL y con el filtro de clase de bolsillo
(rigid / flexible / cryptic) que usa el resto del paper. Las versiones anteriores tenian dos
problemas distintos:

  - la tabla por prediccion se calculaba sobre el set comun VIEJO (1 831 predicciones, sin
    filtrar por clase) y su epigrafe la describia como "copy level", cuando el n constante
    entre 1, 3 y 5 copias muestra que la unidad es la prediccion;
  - la tabla por copia se calculaba sobre TODAS las predicciones con QC ok sin filtrar por
    clase (13 378 / 2 882 / 5 615 predicciones).

Dos preguntas distintas, que conviene no mezclar:

  por prediccion   la metrica, >= dice si la prediccion encontro el sitio?
                   Una observacion por prediccion; positivo = alguna copia sobre el ligando.
  por copia        dentro de una prediccion, >= ordena bien las copias?
                   Una observacion por copia; positivo = esa copia sobre el ligando.
                   Solo las tres metricas que varian copia a copia.

AUC con IC 95 % por bootstrap sobre las observaciones (2 000 remuestreos, semilla fija).
Clasificadores combinados: regresion logistica sobre las metricas estandarizadas, AUC fuera
de muestra por validacion cruzada estratificada de 5 pliegues.

  python scripts/21_tableS_confidence_auc.py

Salidas (Set_Paper/results_paper/):
  tableS_auc_per_prediction.csv
  tableS_auc_per_copy.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PAPER = Path(__file__).resolve().parents[1]
REPL = PAPER.parent / "Set_Replicas"
sys.path.insert(0, str(REPL / "src"))
from silc_boltz.config import load_config  # noqa: E402

NEW_CLS = PAPER / "clasification" / "resumen_sistemas_clasificacion_Dic.csv"
POCKETS = ["rigid", "flexible", "cryptic"]
CONCS = [1, 3, 5]
CUT = 2.5
NBOOT = 2000
SEED = 0
OUT = PAPER / "results_paper"

# metricas de prediccion: columna -> etiqueta. Signo +1 si mas alto = mas confianza.
PRED_METRICS = [
    ("complex_iplddt", "complex ipLDDT", +1),
    ("best_probe_plddt", "probe pLDDT", +1),
    ("confidence_score", "confidence score", +1),
    ("iptm", "ipTM", +1),
    ("best_probe_pae", "probe interface PAE", -1),
    ("complex_plddt", "complex pLDDT", +1),
    ("ptm", "pTM", +1),
    ("complex_ipde", "complex iPDE", -1),
    ("complex_pde", "complex PDE", -1),
]
COPY_METRICS = [("probe_plddt", "probe pLDDT", +1),
                ("probe_pae", "probe interface PAE", -1),
                ("iptm_chain", "probe chain ipTM", +1)]


def auc_ci(y, s, rng):
    """AUC y IC 95 % por bootstrap."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    ok = ~np.isnan(s)
    y, s = y[ok], s[ok]
    if len(np.unique(y)) < 2:
        return np.nan, np.nan, np.nan, len(y), int(y.sum())
    a = roc_auc_score(y, s)
    n = len(y)
    boots = np.empty(NBOOT)
    for b in range(NBOOT):
        i = rng.integers(0, n, n)
        boots[b] = roc_auc_score(y[i], s[i]) if len(np.unique(y[i])) == 2 else np.nan
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return a, lo, hi, n, int(y.sum())


def cv_auc(X, y, seed=SEED):
    """AUC fuera de muestra de una regresion logistica, 5 pliegues estratificados."""
    X = np.asarray(X, dtype=float)
    ok = ~np.isnan(X).any(axis=1)
    X, y = X[ok], np.asarray(y)[ok]
    pred = np.zeros(len(y))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    for tr, te in cv.split(X, y):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        m.fit(X[tr], y[tr])
        pred[te] = m.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, pred), len(y), int(y.sum())


def load():
    cls = (pd.read_csv(NEW_CLS, usecols=["system", "classification"])
           .rename(columns={"system": "case_id", "classification": "pocket"}))
    runs, cops = [], []
    for s in ("apo", "holo"):
        cfg = load_config(str(REPL / "config" / f"{s}.yaml"))
        res, qc = Path(cfg["results_dir"]), cfg["qc"]
        r = pd.read_csv(res / "probe_runs.csv", low_memory=False)
        sites = pd.read_csv(res / "reference_sites.csv")
        good = set(sites.loc[sites.lig_match.isin(qc["lig_match_ok"]), "case_id"])
        r = r[(r.model == 0) & r.status.eq("ok") & r.case_id.isin(good)
              & (r.align_rmsd <= qc["max_align_rmsd"])
              & (r.seq_identity >= qc["min_seq_identity"]) & r.conc.isin(CONCS)].copy()
        c = pd.read_csv(res / "probe_copies.csv")
        c = c[c.model == 0]
        ipt = pd.read_csv(res / "probe_chain_iptm.csv")
        ipt = ipt[ipt.model == 0]
        c = c.merge(ipt[["run", "probe_chain", "iptm_chain"]], on=["run", "probe_chain"], how="left")
        runs.append(r.assign(set=s))
        cops.append(c.assign(set=s))
    r = pd.concat(runs).merge(cls, on="case_id")
    r = r[r.pocket.isin(POCKETS)].copy()
    # set comun: pares caso-sonda con prediccion en 1, 3 y 5 copias
    k = r.groupby(["set", "case_id", "probe"]).conc.apply(lambda s: set(CONCS) <= set(s))
    keep = set(k[k].index)
    r = r[[x in keep for x in zip(r.set, r.case_id, r.probe)]].copy()
    r["hit"] = r.best_min_dist <= CUT
    c = pd.concat(cops)
    c = c[c.run.isin(set(r.run))].merge(r[["run", "case_id", "probe", "conc", "pocket"]], on="run")
    c["hit"] = c.min_dist <= CUT
    return r, c


def main():
    rng = np.random.default_rng(SEED)
    runs, cops = load()
    print(f"set comun: {runs.groupby('conc').size().to_dict()} predicciones; "
          f"{runs.drop_duplicates(['set','case_id','probe']).shape[0]} pares caso-sonda")
    print(f"copias: {cops.groupby('conc').size().to_dict()}\n")

    # --- por prediccion
    rows, csv = [], []
    for col, lab, sign in PRED_METRICS:
        row = {"Confidence metric": lab}
        for c in CONCS:
            g = runs[runs.conc == c]
            a, lo, hi, n, npos = auc_ci(g.hit.values, sign * g[col].values, rng)
            row[f"{c} cop."] = f"{a:.2f} [{lo:.2f}–{hi:.2f}]"
            csv.append(dict(metric=lab, conc=c, auc=a, lo=lo, hi=hi, n=n, n_pos=npos))
        rows.append(row)
    top5 = [m for m in PRED_METRICS[:5]]
    for name, mets in (("Top 5 combined", top5), ("All metrics combined", PRED_METRICS)):
        row = {"Confidence metric": name}
        for c in CONCS:
            g = runs[runs.conc == c]
            X = np.column_stack([s * g[col].values for col, _, s in mets])
            a, n, npos = cv_auc(X, g.hit.values)
            row[f"{c} cop."] = f"{a:.2f}"
            csv.append(dict(metric=name, conc=c, auc=a, lo=np.nan, hi=np.nan, n=n, n_pos=npos))
        rows.append(row)
    t1 = pd.DataFrame(rows).set_index("Confidence metric")
    print("POR PREDICCION (ROC AUC [IC 95 %])")
    print(t1.to_string())
    n1 = {c: (int((runs.conc == c).sum()), int(runs.loc[runs.conc == c, "hit"].sum())) for c in CONCS}
    print("n =", ", ".join(f"{a:,} predicciones ({b:,} aciertos) con {c}" for c, (a, b) in n1.items()))

    # --- por copia
    probes = sorted(cops.probe.unique())
    rows2, csv2 = [], []
    for p in probes + ["all"]:
        row = {"Probe": "All probes" if p == "all" else p.capitalize()}
        for c in CONCS:
            g = cops[(cops.conc == c) & ((cops.probe == p) | (p == "all"))]
            for col, lab, sign in COPY_METRICS:
                a, lo, hi, n, npos = auc_ci(g.hit.values, sign * g[col].values, rng)
                row[f"{c} cop. {lab.replace('probe ', '')}"] = f"{a:.2f}"
                csv2.append(dict(probe=row["Probe"], conc=c, metric=lab, auc=a, lo=lo, hi=hi,
                                 n=n, n_pos=npos))
        rows2.append(row)
    t2 = pd.DataFrame(rows2).set_index("Probe")
    print("\nPOR COPIA (ROC AUC)")
    print(t2.to_string())
    n2 = {c: (int((cops.conc == c).sum()), int(cops.loc[cops.conc == c, "hit"].sum())) for c in CONCS}
    print("n =", ", ".join(f"{a:,} copias ({b:,} sobre el ligando) con {c}" for c, (a, b) in n2.items()))

    OUT.mkdir(exist_ok=True)
    pd.DataFrame(csv).to_csv(OUT / "tableS_auc_per_prediction.csv", index=False, float_format="%.4f")
    pd.DataFrame(csv2).to_csv(OUT / "tableS_auc_per_copy.csv", index=False, float_format="%.4f")
    print(f"\n{OUT}/tableS_auc_per_prediction.csv\n{OUT}/tableS_auc_per_copy.csv")


if __name__ == "__main__":
    main()

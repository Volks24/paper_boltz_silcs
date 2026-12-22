#!/usr/bin/env python3
"""Discriminador conjunto: combinar las metricas de confianza de Boltz, POR PREDICCION.

Pregunta: con lo que Boltz reporta, ¿se puede saber si una prediccion encontro el sitio?
Positivo = al menos una copia de sonda con un atomo pesado a <= cut A del ligando del cristal
(mismo criterio que la Tabla 1). Una fila por prediccion (caso x sonda x nº de copias,
muestra 0 de Boltz). Las metricas por copia se resumen: pLDDT e ipTM por el maximo, PAE por
el minimo (NO se usa la copia mas cercana al ligando: seria mirar la etiqueta).

Modelo: regresion logistica sobre las metricas estandarizadas. El AUC se mide FUERA DE
MUESTRA con validacion cruzada agrupada por caso (GroupKFold), para que el mismo bolsillo
no caiga a la vez en entrenamiento y en test; combinar variables sube el AUC por
construccion, asi que un numero en muestra no seria honesto. IC 95 % por bootstrap de casos.

  python scripts/joint_classifier.py                   # set common, 1/3/5 copias
  python scripts/joint_classifier.py --top 5           # modelo con las 5 mejores (def. 5)
  python scripts/joint_classifier.py --subset all

Salidas (results_paper/parametros/): joint_classifier[_common].png y .csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from roc_curves import METRICS, load  # noqa: E402
from silc_boltz.tables import draw_table  # noqa: E402

CONCS = [1, 3, 5]
N_BOOT = 1000
RAMP = ["#f4f9fe", "#dcebfc", "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec"]
LO, HI = 0.50, 0.75


def auc(score, label):
    npos = int(label.sum())
    nneg = len(label) - npos
    if not npos or not nneg:
        return np.nan
    r = rankdata(score)
    return float((r[label].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def boot_ci(score, label, groups, rng):
    """IC 95 % remuestreando casos (las predicciones de un caso no son independientes)."""
    idx_by_g = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    vals = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(idx_by_g), len(idx_by_g))
        sel = np.concatenate([idx_by_g[i] for i in pick])
        vals.append(auc(score[sel], label[sel]))
    return np.nanpercentile(vals, [2.5, 97.5])


def oof_scores(X, y, groups, n_splits=5):
    """Puntajes fuera de muestra de la regresion logistica (CV agrupada por caso)."""
    out = np.full(len(y), np.nan)
    n = min(n_splits, len(np.unique(groups)))
    for tr, te in GroupKFold(n_splits=n).split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        m.fit(X[tr], y[tr])
        out[te] = m.predict_proba(X[te])[:, 1]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subset", default="common", choices=["common", "all"])
    ap.add_argument("--top", type=int, default=5, help="cuantas metricas usa el modelo reducido")
    ap.add_argument("--probes", nargs="+", default=["phenol", "ethanol"],
                    help="sondas que se reportan por separado con el modelo conjunto")
    ap.add_argument("--out-dir", default="results_paper/parametros")
    args = ap.parse_args()

    preds, _ = load(args.subset)
    cols = [m for m, _, _ in METRICS]
    labels = {m: lab for m, lab, _ in METRICS}
    signs = {m: s for m, _, s in METRICS}
    rng = np.random.default_rng(0)

    rows = []
    for conc in CONCS:
        d = preds[preds.conc == conc].dropna(subset=cols).copy()
        y = d.hit.to_numpy(bool)
        g = d.case_id.to_numpy()
        X = d[cols].to_numpy(float)

        # metricas sueltas (sin ajuste: el AUC de una sola variable no se sobreajusta)
        singles = []
        for m in cols:
            a = auc(signs[m] * d[m].to_numpy(float), y)
            singles.append((m, a))
            lo, hi = boot_ci(signs[m] * d[m].to_numpy(float), y, g, rng)
            rows.append(dict(conc=conc, model=labels[m], kind="single", auc=a, ci_lo=lo, ci_hi=hi,
                             n=len(y), n_pos=int(y.sum()), probe="all"))
        best = [m for m, _ in sorted(singles, key=lambda t: -t[1])[:args.top]]

        # modelos combinados, AUC fuera de muestra
        for name, use in ((f"Top {args.top} combined", best), ("All metrics combined", cols)):
            s = oof_scores(X[:, [cols.index(m) for m in use]], y, g)
            ok = ~np.isnan(s)
            a = auc(s[ok], y[ok])
            lo, hi = boot_ci(s[ok], y[ok], g[ok], rng)
            rows.append(dict(conc=conc, model=name, kind="combined", auc=a, ci_lo=lo, ci_hi=hi,
                             n=int(ok.sum()), n_pos=int(y[ok].sum()), probe="all",
                             features=" + ".join(labels[m] for m in use)))
            # el mismo modelo conjunto, evaluado dentro de cada sonda pedida
            if name.startswith("Top"):
                for pr in args.probes:
                    sel = ok & (d.probe.to_numpy() == pr)
                    if sel.sum() < 30 or len(np.unique(y[sel])) < 2:
                        continue
                    a2 = auc(s[sel], y[sel])
                    lo2, hi2 = boot_ci(s[sel], y[sel], g[sel], rng)
                    rows.append(dict(conc=conc, model=f"{name} — {pr.capitalize()}", kind="probe",
                                     auc=a2, ci_lo=lo2, ci_hi=hi2, n=int(sel.sum()),
                                     n_pos=int(y[sel].sum()), probe=pr))
        print(f"x{conc}: {len(y):,} predicciones, {100 * y.mean():.0f} % positivas; "
              f"top{args.top} = {', '.join(labels[m] for m in best)}")

    tab = pd.DataFrame(rows)
    od = ROOT / args.out_dir
    od.mkdir(parents=True, exist_ok=True)
    name = "joint_classifier" + ("_common" if args.subset == "common" else "")
    tab.to_csv(od / f"{name}.csv", index=False, float_format="%.4f")

    # tabla: filas = modelo (sueltas ordenadas por AUC con 1 copia, luego los combinados)
    from matplotlib.colors import LinearSegmentedColormap, to_hex
    cmap = LinearSegmentedColormap.from_list("auc", RAMP)
    order = (tab[(tab.conc == 1) & (tab.kind == "single")].sort_values("auc", ascending=False).model.tolist()
             + [m for m in tab[tab.kind != "single"].model.unique()])
    v = tab.pivot_table(index="model", columns="conc", values="auc").reindex(order)[CONCS]
    txt = tab.assign(t=tab.apply(lambda r: f"{r.auc:.2f} [{r.ci_lo:.2f}–{r.ci_hi:.2f}]", axis=1)) \
             .pivot_table(index="model", columns="conc", values="t", aggfunc="first").reindex(order)[CONCS]
    txt.columns = [f"{c} cop{'y' if c == 1 else 'ies'}" for c in CONCS]
    txt.index.name = "Score"
    colors = v.map(lambda x: to_hex(cmap(np.clip((x - LO) / (HI - LO), 0, 1))))
    colors.columns = txt.columns
    sub = " · common pairs" if args.subset == "common" else ""
    draw_table(txt.fillna("–").astype(object),
               "Can Boltz confidence tell whether a prediction found the site?" + sub,
               od / f"{name}.png", bold_last_col=False, first_col_w=3.1, col_w=1.5, cell_colors=colors,
               note="One row per prediction; positive = at least one probe copy ≤ 2.5 Å from a crystal-ligand "
                    "heavy atom.\nPer-copy metrics summarised over the copies (pLDDT and ipTM: max, PAE: min). "
                    "Combined scores are logistic\nregressions scored OUT OF SAMPLE (5-fold CV grouped by case). "
                    "AUC [95 % CI, bootstrap by case].\nShading: 0.50 (chance) to 0.75.")
    print("\n" + txt.to_string())
    print(f"\n-> {(od / name).relative_to(ROOT)}.png")


if __name__ == "__main__":
    main()

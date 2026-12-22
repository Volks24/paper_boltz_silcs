#!/usr/bin/env python3
"""Tabla del SI (seccion S1): analisis de sensibilidad de la definicion de criptico.

La clase criptica se define solo por "P2RANK no ve el bolsillo en el apo", sin exigir que si
lo vea en el holo (ver Pocket Classification). Eso deja dos poblaciones muy distintas:

  estricto : P2RANK ciego en el apo y lo VE en el holo (DCA <= 4 A y p >= 0.7). Es la firma
             de libro de un bolsillo criptico: no esta en el apo y aparece con el ligando,
             con dos evidencias independientes en vez de una ausencia.
  resto    : P2RANK ciego en los dos estados. Aca "criptico" podria estar reflejando que el
             predictor falla con esa proteina y no que el bolsillo este cerrado en el apo.

Si la deteccion fuera menor en los estrictos, los numeros del paper estarian sostenidos por
los casos de criptididad peor establecida. La tabla muestra lo contrario.

Mismo criterio que el resto del paper: common set (par caso-sonda con prediccion que pasa QC
en x1, x3 y x5), Boltz sample 0, apo y holo agrupados (aciertos / predicciones sumados),
acierto = atomo pesado de sonda a <= 2.5 A de un atomo pesado del ligando cristalografico.
Los intervalos son bootstrap POR CASO (no por par), porque las 8 sondas de un mismo caso no
son observaciones independientes.

  python scripts/23_tableS_strict_cryptic.py

Salidas (Set_Paper/results_paper/):
  tableS_strict_cryptic.csv  una fila por subconjunto x numero de copias
  tableS_strict_cryptic.png  tabla estilo paper
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parents[1]
REPL = PAPER.parent / "Set_Replicas"
sys.path.insert(0, str(REPL / "src"))
from silc_boltz.tables import draw_table  # noqa: E402

CLASSIFICATION = PAPER / "clasification" / "resumen_sistemas_clasificacion_Dic.csv"
COMMON = PAPER / "results_common" / "common_pairs.csv"
CONCS = [1, 3, 5]
DCA_CUT, PROB_CUT = 4.0, 0.7          # mismos cortes que la clasificacion
N_BOOT, SEED = 2000, 0
OUT = PAPER / "results_paper"

LABELS = {
    "strict": "Cryptic, seen in holo (strict)",
    "rest": "Cryptic, seen in neither",
    "cryptic": "All cryptic",
    "flexible": "Flexible",
    "rigid": "Rigid",
}
ORDER = ["strict", "rest", "cryptic", "flexible", "rigid"]


def p2rank_sees(cls, state):
    """Serie booleana: P2RANK ve el bolsillo de referencia en ese estado (DCA y score)."""
    dca = pd.to_numeric(cls[f"{state}_dca_A"], errors="coerce")
    prob = pd.to_numeric(cls[f"{state}_p2rank_probability"], errors="coerce")
    return dca.le(DCA_CUT) & prob.ge(PROB_CUT)      # NaN -> False, como en la clasificacion


def subsets():
    """{nombre -> set de case_id} sobre los casos del common set."""
    cls = pd.read_csv(CLASSIFICATION)
    cls = cls.rename(columns={"system": "case_id", "classification": "pocket"})
    cls["holo_seen"] = p2rank_sees(cls, "holo")
    d = pd.read_csv(COMMON)
    cases = cls[cls.case_id.isin(set(d.case_id))].set_index("case_id")
    cry = cases[cases.pocket == "cryptic"]
    return d, {
        "strict": set(cry.index[cry.holo_seen]),
        "rest": set(cry.index[~cry.holo_seen]),
        "cryptic": set(cry.index),
        "flexible": set(cases.index[cases.pocket == "flexible"]),
        "rigid": set(cases.index[cases.pocket == "rigid"]),
    }


def rate_ci(g, col, rng):
    """% de acierto y IC 95 % por bootstrap de casos (remuestrea casos, no pares)."""
    hits = g[col].to_numpy(dtype=bool)
    if not len(hits):
        return np.nan, np.nan, np.nan
    pct = 100 * hits.mean()
    by_case = [x[col].to_numpy(dtype=bool) for _, x in g.groupby("case_id", sort=False)]
    n = len(by_case)
    boot = np.empty(N_BOOT)
    for b in range(N_BOOT):
        pick = rng.integers(0, n, n)
        boot[b] = 100 * np.concatenate([by_case[i] for i in pick]).mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return pct, lo, hi


def main():
    d, subs = subsets()
    rng = np.random.default_rng(SEED)
    rows, csv = {}, []
    for name in ORDER:
        g_all = d[d.case_id.isin(subs[name])]
        label = f"{LABELS[name]} (n = {g_all.case_id.nunique()})"
        rows[label] = {}
        for c in CONCS:
            pct, lo, hi = rate_ci(g_all, f"hit_x{c}", rng)
            rows[label][f"{c} copy" if c == 1 else f"{c} copies"] = f"{pct:.1f} [{lo:.0f}–{hi:.0f}]"
            csv.append(dict(subset=name, label=LABELS[name], copies=c,
                            cases=g_all.case_id.nunique(), pairs=len(g_all),
                            hits=int(g_all[f"hit_x{c}"].sum()), pct=pct, ci_lo=lo, ci_hi=hi))
    t = pd.DataFrame(rows).T
    t.index.name = "Pocket subset"
    print(t.to_string())

    out = pd.DataFrame(csv)
    OUT.mkdir(exist_ok=True)
    out.to_csv(OUT / "tableS_strict_cryptic.csv", index=False, float_format="%.3f")
    draw_table(
        t,
        "Table SX. Detection within the cryptic class, by P2Rank in the holo structure",
        OUT / "tableS_strict_cryptic.png",
        note=("Cryptic systems are defined by P2Rank not seeing the pocket in the apo structure; seeing it in the\n"
              "holo structure is not required. Strict: P2Rank sees the reference pocket in the holo structure "
              f"(DCA ≤ {DCA_CUT:.0f} Å and\nprobability ≥ {PROB_CUT}); seen in neither: it does not. "
              "Flexible and rigid pockets are given for reference. A prediction\ncounts as a hit when at least one probe copy "
              "has a heavy atom within 2.5 Å of a heavy atom of the crystallographic\nligand, after Cα superposition on the holo crystal. "
              "Values are per cent of predictions with 95 % confidence intervals\nfrom 2,000 bootstrap resamples of cases, since the eight probes of a case are not independent. "
              "Common set;\nBoltz-2 sample 0; apo and holo sequences pooled; n is the number of cases."),
        col_w=1.35,
        first_col_w=3.8,
        text_cols=False,
    )
    print(f"\n{OUT}/tableS_strict_cryptic.csv")
    print(f"{OUT}/tableS_strict_cryptic.png")


if __name__ == "__main__":
    main()

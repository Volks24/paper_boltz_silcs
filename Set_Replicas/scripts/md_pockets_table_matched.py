#!/usr/bin/env python3
"""Tabla 7 recalculada: MD de solvente mixto vs AISM con criterio PAREJO, mas la fila del azar.

Problema de la Tabla 7 original: MD contaba acierto con atomo del ligando a <= 7 A del CENTRO
de un bolsillo, y AISM con atomo de sonda a <= 2,5 A de un atomo del ligando. Son umbrales que
difieren casi 3x y marcadores de distinta naturaleza, asi que las filas no se pueden leer juntas.

Aca se barre el MISMO umbral T para los dos metodos:
  MD    acierto si  d_center_lig <= T   (centro del bolsillo -> atomo pesado mas cercano del ligando)
  AISM  acierto si  min_dist     <= T   (atomo pesado de sonda -> atomo pesado mas cercano del ligando)

El marcador de AISM es mas exigente EN ESPECIE (un atomo contra el centro de una cavidad), asi
que a T igual AISM juega en desventaja: la comparacion es conservadora a su favor. Eso hay que
decirlo en el texto, no esconderlo.

Fila del azar (solo para MD, donde tiene sentido): probabilidad de acertar eligiendo N bolsillos
al azar de la lista del sistema, exacta por hipergeometrica
    P(al menos uno) = 1 - C(M-K, N) / C(M, N)
con M bolsillos del sistema y K de ellos dentro de T. Se promedia sobre los casos. Sin esta fila,
el "28/28 encontrado en toda la lista" se lee como artefacto del umbral; con ella se ve que el
ranking de MD si aporta senal sobre el azar.

  python scripts/md_pockets_table_matched.py
  python scripts/md_pockets_table_matched.py --cut 2.5 3 5 7

Salida: results_dinamicas/table7_matched.csv y el mismo cuadro por pantalla.
"""
import argparse
from math import comb
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results_dinamicas"
TOPS = [1, 3, 5]
AISM_PROBES = [("phenol", "fenol x1"), ("acetate", "acetato x1"),
               ("phenolacetate", "fenol+acetato x1")]


def md_pockets():
    """Un registro por (caso, bolsillo): rank y distancia al ligando."""
    d = pd.read_csv(RES / "md_pockets.csv")
    d = d.drop_duplicates(["case_id", "pocket_id"])
    return d[["case_id", "pocket_rank", "pocket_id", "d_center_lig"]].dropna(subset=["d_center_lig"])


def aism_hits():
    """min_dist por (sonda, caso) en la muestra 0 (la de mayor confianza)."""
    cop = pd.read_csv(RES / "probe_copies.csv")
    rr = pd.read_csv(RES / "probe_runs.csv", usecols=["run", "model", "status", "case_id", "probe"])
    c = cop.merge(rr, on=["run", "model"])
    c = c[(c.status == "ok") & (c.model == 0)]
    return c.groupby(["probe", "case_id"], as_index=False).min_dist.min()


def chance(M, K, N):
    """P(al menos un acierto) eligiendo N bolsillos distintos al azar de M, con K buenos."""
    N = min(N, M)
    if K <= 0 or M <= 0:
        return 0.0
    if M - K < N:
        return 1.0
    return 1.0 - comb(M - K, N) / comb(M, N)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cut", type=float, nargs="+", default=[2.5, 3.0, 4.0, 5.0, 6.0, 7.0])
    a = ap.parse_args()

    md = md_pockets()
    ai = aism_hits()
    cases = sorted(md.case_id.unique())
    n = len(cases)
    print(f"{n} casos cripticos | bolsillos por caso: "
          f"min {md.groupby('case_id').size().min()}, "
          f"mediana {md.groupby('case_id').size().median():.0f}, "
          f"max {md.groupby('case_id').size().max()}\n")

    rows = []
    for T in a.cut:
        near = md[md.d_center_lig <= T]
        # MD: mejor rank con un bolsillo dentro de T
        best = near.groupby("case_id").pocket_rank.min().reindex(cases)
        for N in TOPS:
            rows.append(dict(cut=T, metodo="MD", fila=f"top-{N}",
                             n_hit=int((best <= N).sum()), n=n))
        rows.append(dict(cut=T, metodo="MD", fila="toda la lista",
                         n_hit=int(best.notna().sum()), n=n))
        # azar
        M = md.groupby("case_id").size().reindex(cases)
        K = near.groupby("case_id").size().reindex(cases).fillna(0).astype(int)
        for N in TOPS:
            p = [chance(int(M[c]), int(K[c]), N) for c in cases]
            rows.append(dict(cut=T, metodo="azar", fila=f"{N} al azar",
                             n_hit=round(sum(p), 1), n=n))
        # AISM
        for pr, lab in AISM_PROBES:
            s = ai[ai.probe == pr]
            if not len(s):
                continue
            rows.append(dict(cut=T, metodo="AISM", fila=lab,
                             n_hit=int((s.min_dist <= T).sum()), n=len(s)))

    df = pd.DataFrame(rows)
    df["pct"] = (100 * df.n_hit / df.n).round(1)
    piv = df.pivot_table(index=["metodo", "fila"], columns="cut", values="pct", sort=False)
    df.to_csv(RES / "table7_matched.csv", index=False)

    print("Aciertos (%) al mismo umbral T, en los 28 pares cripticos")
    print("T (A):".ljust(26) + "".join(f"{c:>8.1f}" for c in a.cut))
    last = None
    for (met, fila), r in piv.iterrows():
        if met != last:
            print(f"-- {met}")
            last = met
        print(f"   {fila:<22}" + "".join(f"{v:>8.1f}" for v in r.values))
    print(f"\nescrito: {RES / 'table7_matched.csv'}")
    print("\nNota: el marcador de AISM (atomo de sonda) es mas exigente en especie que el de MD\n"
          "(centro de cavidad), asi que a T igual la comparacion va en contra de AISM.")


if __name__ == "__main__":
    main()

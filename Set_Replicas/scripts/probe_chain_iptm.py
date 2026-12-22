#!/usr/bin/env python3
"""Extrae el ipTM proteina-sonda de cada copia (pair_chains_iptm) de los JSON de Boltz.

probe_plddt y probe_pae los calculamos nosotros desde los .npz; pair_chains_iptm es la unica
confianza POR COPIA que da el propio Boltz: una matriz cadena x cadena donde la fila 0 es la
proteina y las filas 1..n son las copias de sonda, en el orden en que aparecen en el yaml
(B, C, D, ...). Guardamos iptm_chain = pair_chains_iptm["0"][str(i)], el ipTM de la interfaz
entre la proteina y esa copia.

Lee results_<set>/index.csv (que tiene pdb_path de cada prediccion) y escribe
results_<set>/probe_chain_iptm.csv con run, model, probe_chain, iptm_chain.

  python scripts/probe_chain_iptm.py            # apo y holo, solo model 0
  python scripts/probe_chain_iptm.py --models all
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from silc_boltz.config import load_config  # noqa: E402

CHAINS = "BCDEFGHIJKLMNOPQRSTUVWXYZ"


def iptm_rows(pdb_path):
    """[(probe_chain, iptm)] para una prediccion; [] si falta el JSON o no tiene la matriz."""
    f = pdb_path.with_name("confidence_" + pdb_path.stem + ".json")
    if not f.exists():
        return []
    try:
        m = json.loads(f.read_text()).get("pair_chains_iptm")
    except json.JSONDecodeError:
        return []
    if not m:
        return []
    # la matriz es ASIMETRICA: m[i]["0"] (fila sonda, columna proteina) es el que coincide con
    # ligand_iptm cuando hay una sola copia; m["0"][i] da otra cosa y no sirve.
    out = []
    for k, row in m.items():
        if k == "0" or "0" not in row:              # la fila 0 es la proteina consigo misma
            continue
        i = int(k)
        if i <= len(CHAINS):
            out.append((CHAINS[i - 1], float(row["0"])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["apo", "holo"])
    ap.add_argument("--models", default="0", help="'0' (por defecto) o 'all'")
    args = ap.parse_args()

    for s in args.sets:
        cfg = load_config(ROOT / "config" / f"{s}.yaml")
        res = Path(cfg["results_dir"])
        idx = pd.read_csv(res / "index.csv", usecols=["run", "model", "pdb_path"])
        if args.models != "all":
            idx = idx[idx.model == 0]
        rows, missing = [], 0
        for r in idx.itertuples(index=False):
            got = iptm_rows(ROOT / r.pdb_path)
            if not got:
                missing += 1
                continue
            rows += [dict(run=r.run, model=r.model, probe_chain=ch, iptm_chain=v) for ch, v in got]
        d = pd.DataFrame(rows)
        out = res / "probe_chain_iptm.csv"
        d.to_csv(out, index=False, float_format="%.4f")
        print(f"{s}: {len(idx):,} predicciones ({missing:,} sin pair_chains_iptm) -> {len(d):,} copias"
              f"  {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

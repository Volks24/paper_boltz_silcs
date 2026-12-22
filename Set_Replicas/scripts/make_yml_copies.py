#!/usr/bin/env python3
"""Arma los yaml de Boltz con N copias de sonda para los pares caso-sonda comunes.

Parte de results_paper/summary/common_pairs_cases.csv (scripts/common_pairs_list.py) y, para
cada par, copia su yaml de x1 cambiando solo el id del ligando: una copia -> 'id: B',
N copias -> 'id: [B, C, ...]'. Los nombres de archivo son los mismos que en x1 (y que en los
dirs x3/x5 ya existentes), asi que conservan _apo_/_holo_ para el --match de run_boltz_3.sh.

Salida (en Boltz/YML/): boltz_yml_common_x<N>/ con los yaml y msa_sources.txt, que lista
'<archivo-msa> <set1|set2>' para rehacer el dir msa/ con enlaces en el cluster (link_msa.sh).

  python scripts/make_yml_copies.py            # 7 y 10 copias
  python scripts/make_yml_copies.py 7          # solo 7
"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
YML = ROOT.parent / "YML"
SRC_DIRS = {"set1": YML / "boltz_yml", "set2": YML / "boltz_yml_set2_x1"}
CHAINS = "BCDEFGHIJKLMNOPQRSTUVWXYZ"
PAIRS_CSV = ROOT / "results_paper" / "summary" / "common_pairs_cases.csv"


def source_index():
    """{nombre de corrida x1 -> (set, ruta del yaml)}; gana set1 si esta en los dos."""
    idx = {}
    for s, d in SRC_DIRS.items():
        for f in d.glob("*.yaml"):
            idx.setdefault(f.stem, (s, f))
    return idx


def write_set(n, pairs, idx):
    out = YML / f"boltz_yml_common_x{n}"
    out.mkdir(exist_ok=True)
    ids = "[" + ", ".join(CHAINS[:n]) + "]"
    msa = {}
    for run in pairs:
        s, f = idx[run]
        txt = f.read_text()
        new, k = re.subn(r"^(\s*)id: B$", rf"\g<1>id: {ids}", txt, flags=re.M)
        if k != 1:
            sys.exit(f"{f}: esperaba una linea 'id: B', encontre {k}")
        (out / f.name).write_text(new)
        m = re.search(r"^\s*msa: msa/(\S+)$", txt, flags=re.M)
        if not m:
            sys.exit(f"{f}: sin linea msa")
        msa.setdefault(m.group(1), s)
    (out / "msa_sources.txt").write_text("".join(f"{k} {v}\n" for k, v in sorted(msa.items())))
    print(f"{out.name}: {len(pairs)} yaml, {len(msa)} MSA "
          f"({sum(v == 'set1' for v in msa.values())} set1 / {sum(v == 'set2' for v in msa.values())} set2)")


def main():
    ns = [int(x) for x in sys.argv[1:]] or [7, 10]
    if any(n > len(CHAINS) for n in ns):
        sys.exit(f"maximo {len(CHAINS)} copias (una cadena por copia)")
    d = pd.read_csv(PAIRS_CSV)
    idx = source_index()
    missing = [r for r in d.run_x1 if r not in idx]
    if missing:
        sys.exit(f"{len(missing)} pares sin yaml de origen, p.ej. {missing[0]}")
    print(f"{len(d)} pares caso-sonda ({d.groupby('set').size().to_dict()})")
    for n in ns:
        write_set(n, d.run_x1, idx)


if __name__ == "__main__":
    main()

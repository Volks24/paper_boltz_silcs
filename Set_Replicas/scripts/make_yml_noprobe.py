#!/usr/bin/env python3
"""Arma los yaml SIN SONDA (control) para el set comun de la Figura 1 extendida.

Control que responde "y sin sonda que pasa?": se predice la proteina sola, con el mismo MSA y
la misma secuencia que las corridas con sonda, para poder separar cuanto del acierto aporta la
sonda y cuanto ya estaba en la prediccion de la secuencia sola.

Es UNA corrida por caso y estado de secuencia (no hay dimension de sonda ni de copias), asi que
el set comun de 1454 pares caso-sonda se reduce a 696 corridas (462 apo + 234 holo).

Parte del yaml de x1 de cada caso: copia el bloque de proteina (id, sequence, msa) y descarta el
bloque de ligando. El nombre conserva _apo_/_holo_ para el --match de run_boltz_3.sh y termina en
'_none0', la misma convencion que las corridas sin sonda de Set_Dinamicas.

Salida (en Boltz/YML/): boltz_yml_common_none0/ con los yaml, msa_sources.txt (para rehacer el
dir msa/ con enlaces en el cluster via link_msa.sh) y lista.txt.

  python scripts/make_yml_noprobe.py
"""
import importlib.util
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT.parent / "Set_Paper"
YML = ROOT.parent.parent / "YML"
SRC_DIRS = {"set1": YML / "boltz_yml", "set2": YML / "boltz_yml_set2_x1"}
PAIRS_CSV = ROOT / "results_paper" / "summary" / "common_pairs_cases.csv"
OUT = YML / "boltz_yml_common_none0"


def common_cases():
    """(set, case_id) del set comun x1..x10, via 03b_fig1_copies_x7x10.py."""
    spec = importlib.util.spec_from_file_location("fig1b", PAPER / "scripts" / "03b_fig1_copies_x7x10.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    cls = (pd.read_csv(m.CLS, usecols=["system", "classification"])
           .rename(columns={"system": "case_id", "classification": "pocket"}))
    d = pd.concat([m.qc_runs(s, c) for s, c in m.CONFIGS]).merge(cls, on="case_id")
    d = d[d.pocket.isin(m.POCKETS)].drop_duplicates(["set", "case_id", "probe", "conc"])
    have = d.groupby(["set", "case_id", "probe"]).conc.apply(set)
    full = have[have.apply(lambda s: set(m.CONCS) <= s)]
    f = full.index.to_frame(index=False)
    print(f"set comun x1..x10: {len(f)} pares caso-sonda")
    return f[["set", "case_id"]].drop_duplicates()


def source_index():
    """{nombre de corrida x1 -> (set, ruta del yaml)}; gana set1 si esta en los dos."""
    idx = {}
    for s, d in SRC_DIRS.items():
        for f in d.glob("*.yaml"):
            idx.setdefault(f.stem, (s, f))
    return idx


def strip_ligand(txt, src):
    """Deja solo el bloque de proteina. Verifica que haya exactamente un ligando."""
    lines = txt.splitlines()
    try:
        i = next(k for k, l in enumerate(lines) if re.match(r"^- ligand:$", l))
    except StopIteration:
        sys.exit(f"{src}: sin bloque '- ligand:'")
    if sum(1 for l in lines if re.match(r"^- ligand:$", l)) != 1:
        sys.exit(f"{src}: mas de un bloque de ligando")
    out = lines[:i]
    if not any(re.match(r"^- protein:$", l) for l in out):
        sys.exit(f"{src}: sin bloque '- protein:' antes del ligando")
    if not any(re.match(r"^\s+msa: msa/\S+$", l) for l in out):
        sys.exit(f"{src}: sin linea msa en el bloque de proteina")
    return "\n".join(out) + "\n"


def main():
    cases = common_cases()
    print(f"corridas sin sonda a generar: {len(cases)}  "
          f"({cases.groupby('set').size().to_dict()})")

    pares = pd.read_csv(PAIRS_CSV, usecols=["set", "case_id", "run_x1"])
    # un yaml de origen por (set, case_id): cualquiera sirve, el bloque de proteina es el mismo
    src_run = (pares.sort_values("run_x1").groupby(["set", "case_id"]).run_x1.first())
    idx = source_index()

    OUT.mkdir(exist_ok=True)
    msa, names, faltan = {}, [], []
    for s, case in cases.itertuples(index=False):
        run = src_run.get((s, case))
        if run is None or run not in idx:
            faltan.append((s, case))
            continue
        _, f = idx[run]
        txt = f.read_text()
        # <case>_<apo|holo>_<pdb>_<sonda>1  ->  <case>_<apo|holo>_<pdb>_none0
        name = re.sub(r"_[a-z]+1$", "_none0", run)
        if name == run:
            sys.exit(f"{run}: no pude derivar el nombre sin sonda")
        (OUT / f"{name}.yaml").write_text(strip_ligand(txt, f))
        names.append(name)
        msa[re.search(r"^\s*msa: msa/(\S+)$", txt, flags=re.M).group(1)] = idx[run][0]

    if faltan:
        print(f"\nSIN yaml de origen: {len(faltan)}, p.ej. {faltan[:3]}")
    (OUT / "msa_sources.txt").write_text("".join(f"{k} {v}\n" for k, v in sorted(msa.items())))
    (OUT / "lista.txt").write_text("".join(f"{n}.yaml\n" for n in sorted(names)))
    print(f"\n{OUT.name}: {len(names)} yaml, {len(msa)} MSA "
          f"({sum(v == 'set1' for v in msa.values())} set1 / "
          f"{sum(v == 'set2' for v in msa.values())} set2)")


if __name__ == "__main__":
    main()

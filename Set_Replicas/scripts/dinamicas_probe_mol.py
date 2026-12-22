#!/usr/bin/env python3
"""Que molecula es cada copia de sonda en Set_Dinamicas (run x cadena -> CCD).

Hace falta porque Boltz escribe TODOS los ligandos con resname 'LIG' en el PDB de
salida: en las corridas `phenolacetate` hay dos moleculas distintas (IPH y ACT) y
`probe_copies.probe_resname` no las separa. La identidad sale del yaml de entrada,
que es la fuente autoritativa (`id: B` -> `ccd: IPH`, `id: C` -> `ccd: ACT`).

Se verifica contra el numero de atomos pesados del PDB (IPH 7, ACT 4); si no coincide,
aborta en vez de escribir una tabla dudosa.

Salida: results_dinamicas/probe_mol.csv  (run, probe_chain, ccd, mol)

  python scripts/dinamicas_probe_mol.py
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from silc_boltz.config import load_config  # noqa: E402

# CCD -> nombre de sonda y numero de atomos pesados esperado
CCD = {"IPH": ("phenol", 7), "ACT": ("acetate", 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config" / "dinamicas.yaml"))
    ap.add_argument("--yml-dir", default=str(ROOT / "Set_Dinamicas" / "yml"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    res = cfg["results_dir"]

    rows = []
    for f in sorted(Path(args.yml_dir).glob("*.yaml")):
        d = yaml.safe_load(f.read_text())
        for ent in d.get("sequences", []):
            lig = ent.get("ligand")
            if not lig:
                continue
            ccd = lig["ccd"]
            if ccd not in CCD:
                sys.exit(f"{f.name}: ccd desconocido {ccd!r}; agregalo al dict CCD")
            ids = lig["id"] if isinstance(lig["id"], list) else [lig["id"]]
            for cid in ids:
                rows.append(dict(run_dir=f.stem, probe_chain=cid, ccd=ccd, mol=CCD[ccd][0]))
    mol = pd.DataFrame(rows)

    # el nombre de corrida del indice puede diferir del de la carpeta (conc rearmada)
    idx = pd.read_csv(res / "index.csv", usecols=["run", "run_dir"]).drop_duplicates()
    mol = mol.merge(idx, on="run_dir", how="inner")[["run", "probe_chain", "ccd", "mol"]]

    # control: los atomos pesados medidos tienen que coincidir con el CCD
    cop = pd.read_csv(res / "probe_copies.csv", usecols=["run", "probe_chain", "n_probe_atoms"])
    chk = cop.drop_duplicates(["run", "probe_chain"]).merge(mol, on=["run", "probe_chain"], how="left")
    if chk.mol.isna().any():
        sys.exit(f"{int(chk.mol.isna().sum())} copias sin molecula asignada; revisar los yaml")
    bad = chk[chk.n_probe_atoms != chk.ccd.map(lambda c: CCD[c][1])]
    if len(bad):
        sys.exit(f"{len(bad)} copias con atomos pesados que no coinciden con el CCD:\n{bad.head().to_string()}")

    mol.to_csv(res / "probe_mol.csv", index=False)
    print(f"{len(mol):,} copias en {mol.run.nunique():,} corridas; atomos pesados verificados")
    print(mol.groupby(["mol", "probe_chain"]).size().to_string())
    print(f"-> {(res / 'probe_mol.csv').resolve().relative_to(ROOT)}")


if __name__ == "__main__":
    main()

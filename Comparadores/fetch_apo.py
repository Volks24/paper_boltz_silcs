#!/usr/bin/env python3
"""Baja los cristales APO del set comun, en formato PDB, para correr PocketMiner.

PocketMiner usa mdtraj (md.load), que lee .pdb de forma confiable pero no mmCIF, asi que se
baja .pdb y se registra cual no existe en ese formato (estructuras grandes que RCSB solo
publica como mmCIF). Los holo ya estan en data/references/holo como .cif, para el resto
del pipeline; esto es aparte y solo para los comparadores.

Las cadenas salen del case_id del set comun (Clu<n>_Apo<pdb>_Ch<chain>_...), tomado de los
yaml sin sonda (YML/boltz_yml_common_none0), que son exactamente los 496 casos de la
Figura 1 extendida.

Salida: data/references/apo/<PDB>.pdb  (la ruta que ya espera apo_references_dir en los config)

  python fetch_apo.py            # baja los que faltan
  python fetch_apo.py --force    # vuelve a bajar todo
"""
import argparse
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
YML = PAPER.parent / "YML" / "boltz_yml_common_none0"
OUT = PAPER / "data" / "references" / "apo"
URL = "https://files.rcsb.org/download/{pdb}.pdb"
RX = re.compile(r"^Clu\d+_Apo([0-9A-Za-z]{4})_Ch([0-9A-Za-z]+)_")


def targets():
    """{pdb_id en mayuscula -> set de cadenas} del set comun."""
    d = {}
    for f in YML.glob("*.yaml"):
        m = RX.match(f.stem)
        if m:
            d.setdefault(m.group(1).upper(), set()).add(m.group(2))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--sleep", type=float, default=0.2, help="pausa entre descargas, s")
    a = ap.parse_args()

    tg = targets()
    if not tg:
        sys.exit(f"sin case_id en {YML}")
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{len(tg)} PDB apo unicos "
          f"({sum(len(v) for v in tg.values())} combinaciones pdb+cadena)")

    ok = skip = 0
    fail = []
    for i, pdb in enumerate(sorted(tg), 1):
        dst = OUT / f"{pdb}.pdb"
        if dst.exists() and dst.stat().st_size > 0 and not a.force:
            skip += 1
            continue
        try:
            with urllib.request.urlopen(URL.format(pdb=pdb), timeout=60) as r:
                dst.write_bytes(r.read())
            ok += 1
        except urllib.error.HTTPError as e:
            fail.append((pdb, f"HTTP {e.code}"))
            dst.unlink(missing_ok=True)
        except Exception as e:  # red, timeout
            fail.append((pdb, type(e).__name__))
            dst.unlink(missing_ok=True)
        if i % 50 == 0:
            print(f"  {i}/{len(tg)}  bajados {ok}  ya estaban {skip}  fallaron {len(fail)}")
        time.sleep(a.sleep)

    print(f"\nbajados {ok} | ya estaban {skip} | fallaron {len(fail)}")
    if fail:
        (HERE / "apo_sin_pdb.txt").write_text("".join(f"{p}\t{w}\n" for p, w in fail))
        print(f"los que fallaron quedaron en {HERE / 'apo_sin_pdb.txt'}")
        print("  (HTTP 404 = RCSB no publica .pdb para esa entrada, solo mmCIF)")
        for p, w in fail[:10]:
            print(f"   {p}  {w}")
    # cadenas, para el paso de evaluacion
    with open(HERE / "apo_chains.tsv", "w") as f:
        f.write("pdb\tchains\n")
        for pdb in sorted(tg):
            f.write(f"{pdb}\t{','.join(sorted(tg[pdb]))}\n")
    print(f"cadenas por PDB en {HERE / 'apo_chains.tsv'}")


if __name__ == "__main__":
    main()

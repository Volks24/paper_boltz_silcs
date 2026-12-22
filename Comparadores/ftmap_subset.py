#!/usr/bin/env python3
"""Arma el subconjunto estratificado para FTMap y deja los PDB listos para subir.

FTMap (Kozakov/Vajda, servidor de BU) dockea 16 sondas organicas sobre una estructura, las
agrupa y reporta consensus sites y que tipo de sonda se une en cada uno: las dos mismas
preguntas que el metodo del paper, con docking en vez de cofolding. El servidor tiene
throughput limitado, asi que no se corren los 496 casos sino un subconjunto estratificado.

Criterios de seleccion, en orden:
  1. solo casos del set comun (los 496 de la Figura 1 extendida, via los yaml sin sonda)
  2. solo rigid/flexible/cryptic, N por clase (balanceado, no proporcional: da mas poder
     por clase; la proporcion real de la base es ~65 % cryptic)
  3. un caso por cluster de secuencia (Clu<n>): sin esto se le mandan a FTMap proteinas casi
     identicas y se gasta cuota
  4. un caso por (PDB apo, cadena): la corrida de FTMap es sobre la estructura apo, asi que
     cada estructura enviada mapea a exactamente un caso evaluado
  5. que el cristal apo se haya podido bajar en formato PDB
  6. orden aleatorio con semilla fija (--seed), para que el subconjunto sea representativo
     en tamano. Ordenar por cadena mas corta parece inocente pero sesga fuerte: con 30 por
     clase daba mediana 175 residuos contra 277 del set comun, y dejaba afuera el 33 % de
     los casos por ser mas grandes que el maximo elegido. Con --prefer-small se vuelve al
     orden por tamano, util solo si el throughput de FTMap obliga.

Para cada caso elegido escribe un PDB limpio de una sola cadena en ftmap_input/:
  - un solo MODEL (el primero)
  - solo la cadena del caso
  - solo proteina: se descartan aguas, iones y ligandos (HETATM), salvo MSE, que se convierte
    a MET (SE -> SD) para no abrir un agujero en la secuencia
  - altloc en blanco o 'A'

  python ftmap_subset.py                 # 30 por clase
  python ftmap_subset.py --per-class 20
  python ftmap_subset.py --max-res 600   # descarta cadenas mas largas

Salidas (Comparadores/): ftmap_input/<PDB>_<cadena>.pdb y ftmap_manifest.csv
"""
import argparse
import csv
import random
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
YML = PAPER.parent / "YML" / "boltz_yml_common_none0"
APO = PAPER / "data" / "references" / "apo"
CLS = PAPER / "Set_Paper" / "clasification" / "resumen_sistemas_clasificacion_Dic.csv"
OUT = HERE / "ftmap_input"
CLASSES = ["rigid", "flexible", "cryptic"]
RX = re.compile(r"^(Clu(\d+)_Apo([0-9A-Za-z]{4})_Ch([0-9A-Za-z]+)_Holo[0-9A-Za-z]{4}"
                r"_Ch[0-9A-Za-z]+_Lig[0-9A-Za-z]+_-?\d+)_(apo|holo)_1A9U_none0$")
AA3 = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS",
       "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "SEC", "PYL"}


def clean_chain(src, chain):
    """PDB de una cadena, solo proteina. Devuelve (lineas, n_residuos, descartados)."""
    out, seen, drop = [], set(), defaultdict(int)
    with open(src) as f:
        for ln in f:
            tag = ln[:6]
            if tag == "ENDMDL":
                break
            if tag not in ("ATOM  ", "HETATM"):
                continue
            if ln[21] != chain:
                continue
            alt = ln[16]
            if alt not in (" ", "A"):
                drop["altloc"] += 1
                continue
            res = ln[17:20].strip()
            if tag == "HETATM":
                if res != "MSE":
                    drop[res if res in ("HOH", "WAT") else "hetatm"] += 1
                    continue
                # MSE -> MET para no cortar la cadena
                ln = "ATOM  " + ln[6:17] + "MET" + ln[20:]
                if ln[12:16].strip() == "SE":
                    ln = ln[:12] + " SD " + ln[16:]
                ln = ln[:76] + " S" + ln[78:] if len(ln) > 78 else ln
            elif res not in AA3:
                drop["no_aa"] += 1
                continue
            out.append(ln if ln.endswith("\n") else ln + "\n")
            seen.add(ln[22:27])
    out.append("END\n")
    return out, len(seen), dict(drop)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=30)
    ap.add_argument("--max-res", type=int, default=0, help="descarta cadenas mas largas (0 = sin tope)")
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--prefer-small", action="store_true",
                    help="elegir las cadenas mas cortas en vez de al azar (sesga el tamano)")
    a = ap.parse_args()

    pocket = {}
    with open(CLS) as f:
        for r in csv.DictReader(f):
            pocket[r["system"]] = r["classification"]

    # casos del set comun, con su cluster, pdb apo y cadena
    cases = {}
    for y in YML.glob("*.yaml"):
        m = RX.match(y.stem)
        if not m:
            continue
        case, clu, pdb, ch, _ = m.groups()
        cases[case] = dict(case_id=case, cluster=int(clu), pdb=pdb.upper(), chain=ch,
                           pocket=pocket.get(case, ""))
    print(f"casos del set comun: {len(cases)}")

    # tamano de cadena y disponibilidad del cristal
    OUT.mkdir(exist_ok=True)
    ready, sin_pdb, vacias = [], [], []
    for c in cases.values():
        src = APO / f"{c['pdb']}.pdb"
        if not src.exists():
            sin_pdb.append(c)
            continue
        lines, n, drop = clean_chain(src, c["chain"])
        if n == 0:
            vacias.append(c)
            continue
        c.update(n_res=n, _lines=lines, _drop=drop)
        ready.append(c)
    print(f"  con cristal apo en .pdb y cadena presente: {len(ready)}")
    print(f"  sin .pdb en RCSB: {len(sin_pdb)} | cadena ausente en el cristal: {len(vacias)}")
    if a.max_res:
        antes = len(ready)
        ready = [c for c in ready if c["n_res"] <= a.max_res]
        print(f"  descartadas por > {a.max_res} residuos: {antes - len(ready)}")

    # seleccion: un caso por cluster y por (pdb, cadena), balanceado por clase
    ready.sort(key=lambda c: c["case_id"])              # orden base determinista
    if a.prefer_small:
        ready.sort(key=lambda c: (c["n_res"], c["case_id"]))
    else:
        random.Random(a.seed).shuffle(ready)
    pick, used_clu, used_struc = [], set(), set()
    per = defaultdict(int)
    for c in ready:
        if c["pocket"] not in CLASSES or per[c["pocket"]] >= a.per_class:
            continue
        if c["cluster"] in used_clu or (c["pdb"], c["chain"]) in used_struc:
            continue
        pick.append(c)
        used_clu.add(c["cluster"])
        used_struc.add((c["pdb"], c["chain"]))
        per[c["pocket"]] += 1

    for c in pick:
        (OUT / f"{c['pdb']}_{c['chain']}.pdb").write_text("".join(c["_lines"]))

    cols = ["case_id", "pocket", "cluster", "pdb", "chain", "n_res", "ftmap_file"]
    with open(HERE / "ftmap_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for c in sorted(pick, key=lambda x: (x["pocket"], x["case_id"])):
            w.writerow({k: c.get(k, "") for k in cols}
                       | {"ftmap_file": f"{c['pdb']}_{c['chain']}.pdb"})

    print(f"\nseleccionados: {len(pick)}  {dict(per)}")
    if pick:
        print(f"  residuos por cadena: {min(c['n_res'] for c in pick)}"
              f"-{max(c['n_res'] for c in pick)}")
    print(f"  PDB listos en {OUT}")
    print(f"  manifiesto en {HERE / 'ftmap_manifest.csv'}")
    for cl in CLASSES:
        if per[cl] < a.per_class:
            print(f"  OJO: {cl} quedo con {per[cl]} de {a.per_class} pedidos")


if __name__ == "__main__":
    main()

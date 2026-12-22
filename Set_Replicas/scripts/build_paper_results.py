#!/usr/bin/env python3
"""Arma paper_results/ a partir de config/paper_results.yaml.

Borra y regenera paper_results/{main,supplementary,rnp}/ copiando las tablas/figuras elegidas
con nombre numerado (Table_01_<name>.png/.csv, Table_S01_..., Figure_01_..., RNP: Table_R01_...)
y escribe paper_results/INDEX.md con numero, titulo y archivo de origen.

Uso: python scripts/build_paper_results.py
"""
import shutil
from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CFG = ROOT / "config" / "paper_results.yaml"
OUT = ROOT / "paper_results"
SECTIONS = {"main": "", "supplementary": "S", "rnp": "R"}
TITLES = {"main": "Texto principal", "supplementary": "Material suplementario",
          "rnp": "Runs N' Poses"}
EXTS = (".png", ".csv", ".pdf")


def main():
    cfg = yaml.safe_load(CFG.read_text()) or {}
    lines = [f"# Resultados del paper", "",
             f"Generado {date.today().isoformat()} con scripts/build_paper_results.py "
             f"desde config/paper_results.yaml. No editar a mano.", ""]
    missing = []
    for sec, prefix in SECTIONS.items():
        d = OUT / sec
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        items = cfg.get(sec) or []
        lines += [f"## {TITLES[sec]}", ""]
        if not items:
            lines += ["(vacio)", ""]
            continue
        lines += ["| N | Titulo | Archivos | Origen |", "|---|---|---|---|"]
        count = {"table": 0, "figure": 0}
        for it in items:
            kind = it.get("kind", "table")
            count[kind] += 1
            label = f"{'Table' if kind == 'table' else 'Figure'}_{prefix}{count[kind]:02d}"
            src = ROOT / it["src"]
            copied = []
            for ext in EXTS:
                f = src.with_suffix(ext)
                if f.exists():
                    dst = d / f"{label}_{it['name']}{ext}"
                    shutil.copy2(f, dst)
                    copied.append(dst.name)
            if not copied:
                missing.append(it["src"])
            num = label.replace("_", " ")
            lines.append(f"| {num} | {it.get('title', '')} | {', '.join(copied) or 'FALTA'} "
                         f"| {it['src']} |")
        lines.append("")
    (OUT / "INDEX.md").write_text("\n".join(lines))
    print(f"-> {OUT}")
    if missing:
        print("Sin archivos:", *missing, sep="\n  ")


if __name__ == "__main__":
    main()

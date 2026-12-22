#!/usr/bin/env python3
"""Compara las tablas del paper (results_paper/summary/*.csv) entre una version vieja y la actual.

Lee cada CSV como grilla de texto (sirve para los encabezados de varias filas) y alinea celda a
celda por rotulo de fila. En la salida cada celda numerica que cambio queda como "viejo -> nuevo";
filas que aparecen o desaparecen se marcan en la columna 'cambio'.

Uso: scripts/compare_versions.py resultados_v1_2026-10-29
Salidas: results_paper/comparacion/<tabla>.csv y resumen.csv (cambio maximo por tabla)
"""
import csv
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def grid(path):
    with open(path, newline="") as f:
        return list(csv.reader(f))


def num(s):
    try:
        return float(s)
    except ValueError:
        return None


def header_rows(g):
    """Filas de encabezado: hasta la primera fila cuyo resto tiene algun numero."""
    for i, r in enumerate(g):
        if any(num(c) is not None for c in r[1:]):
            return i
    return len(g)


def compare(old, new):
    h = header_rows(new)
    head, rows_new = new[:h], new[h:]
    rows_old = {r[0]: r for r in old[header_rows(old):]}
    out, max_d = [], 0.0
    for r in rows_new:
        o = rows_old.pop(r[0], None)
        if o is None:
            out.append(r + ["fila nueva"])
            continue
        cells = [r[0]]
        for a, b in zip(o[1:] + [""] * len(r), r[1:]):
            x, y = num(a), num(b)
            if x is not None and y is not None and abs(x - y) > 1e-6:
                cells.append(f"{x:.4g} -> {y:.4g}")
                max_d = max(max_d, abs(x - y))
            else:
                cells.append(b if a == b else f"{a} -> {b}")
        out.append(cells + [""])
    out += [r + ["fila eliminada"] for r in rows_old.values()]
    width = max(len(r) for r in head + [r[:-1] for r in out]) + 1
    head = [r + [""] * (width - len(r) - 1) + ["cambio" if i == len(head) - 1 else ""] for i, r in enumerate(head)]
    out = [r[:-1] + [""] * (width - len(r)) + r[-1:] for r in out]   # la marca siempre en la ultima columna
    return head + out, max_d


def main():
    old_dir = ROOT / sys.argv[1] / "results_paper" / "summary"
    new_dir = ROOT / "results_paper" / "summary"
    out = ROOT / "results_paper" / "comparacion"
    out.mkdir(exist_ok=True)
    summary = []
    for p in sorted(new_dir.glob("*.csv")):
        q = old_dir / p.name
        if not q.exists():
            summary.append(dict(tabla=p.stem, estado="nueva", cambio_max=None))
            continue
        rows, d = compare(grid(q), grid(p))
        with open(out / p.name, "w", newline="") as f:
            csv.writer(f).writerows(rows)
        summary.append(dict(tabla=p.stem, estado="igual" if d == 0 else "cambio", cambio_max=round(d, 2)))
    for q in sorted(old_dir.glob("*.csv")):
        if not (new_dir / q.name).exists():
            summary.append(dict(tabla=q.stem, estado="ya no se genera", cambio_max=None))
    s = pd.DataFrame(summary)
    s.to_csv(out / "resumen.csv", index=False)
    print(s.to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()

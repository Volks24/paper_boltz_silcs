#!/usr/bin/env python3
"""Figura de ejemplo en grilla: una fila por caso, cristal | prediccion AISM.

Pega los PNG que ya dejo scripts/figure_panels.py en results_paper/figures/<case>/ (no
vuelve a renderizar: si queres cambiar la escena o la camara, corre figure_panels.py de
nuevo para ese caso). Cada fila lleva su rotulo con el tipo de bolsillo, el cristal y el
ligando; la leyenda de sondas va una sola vez abajo.

  python scripts/figure_panels.py CASE --seq apo --label "Proteina - ligando (pocket)"   (por caso)
  python scripts/figure_grid.py CASE_RIGIDO CASE_FLEXIBLE CASE_CRIPTICO

Salida: results_paper/fig_examples.png (cambiable con --out)
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_panels import INK, INK2, LIGAND, MUTED, PROBE_COLORS, SURFACE  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ROW_LETTERS = "ABCDEFGH"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 9, "text.color": INK,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def mols_of(meta):
    """[(molecula, distancia)] de la fila: en corridas de mezcla, una entrada por molecula
    (lo escribe figure_panels.py con --chain-mol); si no, una por sonda."""
    return meta.get("mols") or [[p, meta["dists"][p]] for p in meta["probes"]]


def load(case_id, figures):
    d = figures / case_id
    f = d / "panels.json"
    if not f.exists():
        sys.exit(f"falta {f}\ncorre primero: python scripts/figure_panels.py {case_id} --seq apo|holo "
                 f'--label "..."')
    meta = json.loads(f.read_text())
    meta["dir"] = d
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", nargs="+", help="case_id de cada fila, en el orden de la figura")
    ap.add_argument("--figures", default="results_paper/figures")
    ap.add_argument("--out", default="results_paper/fig_examples.png")
    ap.add_argument("--col-width", type=float, default=3.4, help="pulgadas por panel")
    args = ap.parse_args()

    metas = [load(c, ROOT / args.figures) for c in args.cases]
    n = len(metas)
    # alto tal que cada panel quede cuadrado como los PNG: n paneles + (n-1) huecos
    hspace, wspace = 0.30, 0.03
    cw = args.col_width
    fig, axes = plt.subplots(n, 2, figsize=(2 * cw, cw * (n + (n - 1) * hspace)), squeeze=False)

    for i, (m, row) in enumerate(zip(metas, axes)):
        for ax, key in zip(row, ("crystal", "prediction")):
            ax.imshow(mpimg.imread(m["dir"] / m["png"][key]))
            ax.axis("off")
        if i == 0:                                  # encabezados de columna, una sola vez
            row[0].set_title("Crystal", fontsize=10, color=INK, pad=8)
            row[1].set_title("AISM prediction", fontsize=10, color=INK, pad=8)
        # rotulo de la fila, a la izquierda del panel del cristal
        d = "  ".join(f"{name.capitalize()} {v:.1f} Å" for name, v in mols_of(m))
        row[0].text(-0.035, 0.5, f"{ROW_LETTERS[i]}", transform=row[0].transAxes, ha="right", va="center",
                    fontsize=11, color=INK)
        row[0].text(0.0, -0.035, f"{m['label']}\n{m['holo']} · {m['lig']} ({m['n_lig_atoms']} heavy atoms) · "
                    f"{m['seq']} sequence ({m['apo'] if m['seq'] == 'apo' else m['holo']}) · {d}",
                    transform=row[0].transAxes, ha="left", va="top", fontsize=7.5, color=MUTED,
                    linespacing=1.5)

    handles = [Line2D([], [], marker="o", ls="", ms=7, color=PROBE_COLORS.get(p, "#777777"),
                      label=p.capitalize()) for p, _ in mols_of(metas[0])]
    handles.append(Line2D([], [], marker="o", ls="", ms=7, color=LIGAND, label="Crystal ligand"))
    axes[-1][0].legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.20),
                       ncol=len(handles), fontsize=8.5, labelcolor=INK2, handletextpad=0.4,
                       columnspacing=1.6)

    note = ("One copy of each probe, Boltz sample 0; each prediction superposed on its holo crystal by Cα, and "
            "both panels of a row share the camera.\nDistances: closest probe heavy atom to a crystal-ligand "
            "heavy atom. In the right-hand panels the crystal ligand\nis drawn faintly for reference.")
    fig.text(0.5, -0.01, note, ha="center", va="top", fontsize=7.5, color=MUTED, linespacing=1.5)
    fig.subplots_adjust(wspace=wspace, hspace=hspace)

    out = ROOT / args.out
    fig.savefig(out)
    print(f"-> {out.relative_to(ROOT)}  ({n} filas: " + ", ".join(m["label"] for m in metas) + ")")


if __name__ == "__main__":
    main()

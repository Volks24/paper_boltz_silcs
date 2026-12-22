#!/usr/bin/env python3
"""Figura de ejemplo en dos paneles: cristal holo | prediccion AISM con sus sondas.

Los dos paneles comparten la camara: ChimeraX abre todo en una sesion, fija la vista una
sola vez sobre el ligando y guarda dos PNG prendiendo y apagando lo que corresponde, asi
que las dos imagenes se pueden comparar directamente.

  A  cristal holo: cartoon de la cadena, residuos del sitio en palitos finos y el ligando
     en palitos gruesos oscuros
  B  prediccion de Boltz para la secuencia apo (u holo): su cartoon y las sondas en bolitas
     de color, con el ligando del cristal tenue de fondo como referencia

Usa scripts/figure_case.py (prepare) para superponer y escribir los PDB, y despues compone
los dos PNG con matplotlib (rotulos y leyenda de sondas).

  python scripts/figure_panels.py CASE_ID --probes acetate phenol ethanol --seq apo
  python scripts/figure_panels.py CASE_ID --label "Abl kinase - imatinib (cryptic)"

Necesita chimerax en el PATH (o --chimerax RUTA). Salidas en results_paper/figures/<case>/:
panel_crystal.png, panel_prediction.png, scene_panels.cxc y figure_panels.png (la compuesta).
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_case import prepare  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# Paleta de referencia (skill dataviz), slots categoricos en el orden de las sondas de la
# Tabla 1 / fig_copies_curve, para que una sonda tenga el mismo color en todo el paper.
INK, INK2, MUTED, SURFACE = "#0b0b0b", "#52514e", "#898781", "#ffffff"
PROBE_COLORS = {"acetate": "#2a78d6", "acetamide": "#eb6834", "acetonitrile": "#1baf7a",
                "phenol": "#eda100", "isopropanol": "#e87ba4", "ethanol": "#008300",
                "benzene": "#6250d6", "methylammonium": "#e34948"}
CARTOON, SITE, LIGAND, LIGAND_FAINT = "#9aa6b2", "#59646f", "#2b2b2b", "#7a828a"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 9, "text.color": INK,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def scene(p, seq, pad, width, chain_mol=None, tr_crystal=40, tr_pred=52):
    """Script de ChimeraX: abre todo, fija la vista una vez y guarda los dos paneles."""
    out, done, lig_sel, site_sel = p["out"], p["done"], p["lig_sel"], p["site_sel"]
    pred = "#2"                                    # la prediccion de la primera sonda, como cartoon
    probe_sels = {pr: f"#{i}/B,C,D,E,F,G,H,I,J,K" for i, pr in enumerate(done, start=2)}
    png = {k: (out / f"panel_{k}.png").as_posix() for k in ("crystal", "prediction")}

    cxc = [f"# {p['first'].case_id} - generado por scripts/figure_panels.py",
           "set bgColor white", f"open {(out / 'crystal.pdb').as_posix()} name crystal"]
    cxc += [f"open {(out / f'model_{pr}.pdb').as_posix()} name {pr}" for pr in done]
    cxc += ["hide #* atoms", "hide #* cartoons", "hide #* ribbons", "hide #* surfaces",
            "hide #* pseudobonds",
            "lighting soft", "graphics silhouettes false",
            # --- panel A: cristal holo
            "show #1 cartoons", f"color #1 {CARTOON} cartoons", f"transparency #1 {tr_crystal} cartoons",
            f"show {site_sel} atoms", f"style {site_sel} stick", f"color {site_sel} {SITE}",
            f"size {site_sel} stickRadius 0.09",
            f"show {lig_sel} atoms", f"style {lig_sel} stick", f"color {lig_sel} {LIGAND}",
            f"size {lig_sel} stickRadius 0.26",
            # la camara se fija aca (ya hay objetos visibles) y no se vuelve a tocar:
            # los dos paneles quedan alineados y se pueden comparar directamente
            f"view {lig_sel} pad {pad}", "clip off",
            f"save {png['crystal']} width {width} supersample 3 transparentBackground false",
            # --- panel B: prediccion; el ligando del cristal queda tenue de fondo
            "hide #1 cartoons", f"hide {site_sel} atoms",
            f"color {lig_sel} {LIGAND_FAINT}", f"size {lig_sel} stickRadius 0.22",
            f"transparency {lig_sel} 10 atoms",
            f"show {pred} cartoons", f"color {pred} {CARTOON} cartoons",
            f"transparency {pred} {tr_pred} cartoons"]
    for i, pr in enumerate(done, start=2):
        # con chain_mol, cada cadena de sonda lleva el color de SU molecula (corridas de mezcla,
        # donde una sola prediccion trae dos moleculas distintas: B = fenol, C = acetato)
        if chain_mol:
            items = [(f"#{i}/{cid}", PROBE_COLORS.get(chain_mol.get(cid, pr), "#777777"))
                     for cid, _ in p["copies"][pr]]
        else:
            items = [(probe_sels[pr], PROBE_COLORS.get(pr, "#777777"))]
        for sel, c in items:
            cxc += [f"show {sel} atoms", f"style {sel} ball", f"color {sel} {c}",
                    f"size {sel} ballScale 0.30 stickRadius 0.22"]
    cxc += [f"save {png['prediction']} width {width} supersample 3 transparentBackground false"]
    (out / "scene_panels.cxc").write_text("\n".join(cxc) + "\n")
    return out / "scene_panels.cxc", png


def compose(p, png, label, seq, probes_label, chain_mol=None):
    """Pega los dos PNG con sus rotulos y la leyenda de sondas."""
    first, dists = p["first"], p["dists"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.0))
    titles = [f"A   Crystal  ({first.holo}, {first.lig_resname})",
              f"B   AISM prediction  ({probes_label})"]
    for ax, key, title in zip(axes, ("crystal", "prediction"), titles):
        ax.imshow(mpimg.imread(png[key]))
        ax.set_title(title, fontsize=9.5, loc="left", color=INK, pad=6)
        ax.axis("off")

    if chain_mol:   # una entrada por copia, con el nombre de su molecula y su propia distancia
        handles = [Line2D([], [], marker="o", ls="", ms=6,
                          color=PROBE_COLORS.get(chain_mol.get(cid, pr), "#777777"),
                          label=f"{chain_mol.get(cid, pr).capitalize()}  ({d:.1f} Å)")
                   for pr in p["done"] for cid, d in p["copies"][pr]]
    else:
        handles = [Line2D([], [], marker="o", ls="", ms=6, color=PROBE_COLORS.get(pr, "#777777"),
                          label=f"{pr.capitalize()}  ({dists[pr]:.1f} Å)") for pr in p["done"]]
    handles.append(Line2D([], [], marker="o", ls="", ms=6, color=LIGAND, label=f"{first.lig_resname} (crystal)"))
    axes[1].legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.02), ncol=2,
                   fontsize=7.5, labelcolor=INK2, handletextpad=0.4, columnspacing=1.2)

    seq_pdb = first.apo if seq == "apo" else first.holo
    note = (f"{label}  ·  Boltz given the {seq} sequence ({seq_pdb}), one copy of each probe, sample 0; "
            f"prediction superposed on the\nholo crystal by Cα. Distances: closest probe heavy atom to a "
            f"{first.lig_resname} heavy atom.")
    fig.text(0.5, 0.0, note, ha="center", va="top", fontsize=7.5, color=MUTED, linespacing=1.5)
    fig.subplots_adjust(wspace=0.04)

    out = p["out"] / "figure_panels.png"
    fig.savefig(out)
    plt.close(fig)
    # datos del caso, para que figure_grid.py pueda rearmar la grilla sin volver a renderizar
    (p["out"] / "panels.json").write_text(json.dumps(
        dict(case_id=str(first.case_id), holo=str(first.holo), apo=str(first.apo), seq=seq,
             lig=str(first.lig_resname), n_lig_atoms=p["n_lig_atoms"], label=label,
             probes=p["done"], dists={k: round(v, 2) for k, v in p["dists"].items()},
             # corridas de mezcla: una entrada por copia, para que figure_grid.py rotule
             # cada molecula con su propia distancia y no la corrida entera
             mols=([[chain_mol.get(cid, pr), round(d, 2)]
                    for pr in p["done"] for cid, d in p["copies"][pr]] if chain_mol else None),
             png={k: Path(v).name for k, v in png.items()}), indent=2) + "\n")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case_id")
    ap.add_argument("--probes", nargs="+", default=["acetate", "phenol", "ethanol"])
    ap.add_argument("--seq", choices=["apo", "holo"], default="apo")
    ap.add_argument("--conc", type=int, default=1)
    ap.add_argument("--label", default="", help="texto del pie (proteina, ligando, tipo de bolsillo)")
    ap.add_argument("--pad", type=float, default=0.25, help="margen de la camara alrededor del ligando")
    ap.add_argument("--site-cutoff", type=float, default=4.5, help="radio de los residuos del sitio (A)")
    ap.add_argument("--width", type=int, default=1400, help="ancho en px de cada panel")
    ap.add_argument("--chimerax", default=shutil.which("chimerax") or "/usr/bin/chimerax")
    ap.add_argument("--out", default="results_paper/figures")
    ap.add_argument("--config", default=None,
                    help="config a usar (por defecto config/<seq>.yaml); p. ej. config/dinamicas.yaml")
    ap.add_argument("--transparency", type=int, nargs=2, default=[40, 52], metavar=("A", "B"),
                    help="transparencia del cartoon en cada panel (subirla si tapa el sitio)")
    ap.add_argument("--chain-mol", nargs="+", default=None, metavar="CADENA=MOLECULA",
                    help="color y rotulo por cadena de sonda, para corridas de mezcla "
                         "(ej. --chain-mol B=phenol C=acetate)")
    args = ap.parse_args()

    chain_mol = dict(kv.split("=", 1) for kv in args.chain_mol) if args.chain_mol else None
    p = prepare(args.case_id, args.probes, args.seq, args.conc, args.out,
                site_cutoff=args.site_cutoff, config=args.config)
    if not p["done"]:
        sys.exit("ninguna sonda se pudo superponer")
    cxc, png = scene(p, args.seq, args.pad, args.width, chain_mol, *args.transparency)
    print("\n".join(p["info"]))

    if not Path(args.chimerax).exists():
        sys.exit(f"\nno encuentro chimerax ({args.chimerax}); corre a mano:\n  chimerax --offscreen "
                 f"--silent --exit {cxc}")
    subprocess.run([args.chimerax, "--offscreen", "--silent", "--exit", str(cxc)], check=True)

    if chain_mol:
        probes_label = " + ".join(dict.fromkeys(
            chain_mol.get(cid, pr).capitalize() for pr in p["done"] for cid, _ in p["copies"][pr]))
    else:
        probes_label = ", ".join(pr.capitalize() for pr in p["done"])
    out = compose(p, png, args.label or args.case_id, args.seq, probes_label, chain_mol)
    print(f"\n-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

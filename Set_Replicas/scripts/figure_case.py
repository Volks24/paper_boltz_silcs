#!/usr/bin/env python3
"""Prepara los archivos de una figura de ejemplo: cristal holo + sondas predichas superpuestas.

Para un caso (case_id) y una lista de sondas, toma la prediccion de Boltz (muestra 0, 1 copia,
secuencia apo u holo), la superpone sobre el cristal holo con la misma rutina del paso 3
(CA alineados por secuencia, descarte iterativo) y escribe en <out>/<case_id>/:

  crystal.pdb        cadena holo del cristal + ligando (marco de referencia)
  model_<probe>.pdb  prediccion de Boltz ya rotada al marco del cristal (proteina + sonda)
  scene.cxc          script de ChimeraX que arma la escena superpuesta y guarda el PNG
  info.txt           distancias sonda-ligando y residuos del sitio

Uso:
  python scripts/figure_case.py CASE_ID --probes acetate phenol ethanol --seq apo
  chimerax --offscreen --silent --exit <out>/<case_id>/scene.cxc
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB import PDBIO, Select

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from silc_boltz import structures as st  # noqa: E402
from silc_boltz.config import ROOT, load_config  # noqa: E402

# Colores de las sondas en la escena (ChimeraX).
PROBE_COLORS = {"acetate": "#e45756", "phenol": "#4c78a8", "ethanol": "#f2a93b",
                "acetamide": "#54a24b", "acetonitrile": "#b279a2", "benzene": "#72b7b2",
                "isopropanol": "#ff9da6", "methylammonium": "#9d755d"}


def _key(residue):
    return residue.get_parent().id, residue.id


class _Keep(Select):
    """PDBIO.set_structure puede reconstruir la jerarquia, asi que se filtra por (cadena, id)."""

    def __init__(self, residues):
        self.keep = {_key(r) for r in residues}

    def accept_residue(self, residue):
        return _key(residue) in self.keep

    def accept_atom(self, atom):
        return atom.element != "H"


def write_pdb(structure, residues, path):
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(path), _Keep(residues))


def prepare(case_id, probes, seq="apo", conc=1, out_root="results_paper/figures", site_cutoff=None,
            config=None):
    """Escribe crystal.pdb y model_<probe>.pdb e info.txt; devuelve los datos de la escena.

    site_cutoff: radio (A) de los residuos del sitio; por defecto el site_cutoff de la config.
    config: ruta a la config a usar; por defecto config/<seq>.yaml (Set_Replicas). Para otros
    sets (p. ej. config/dinamicas.yaml) hay que pasarla explicitamente.
    Devuelve dict con out, done (sondas resueltas), lig_sel/site_sel (selecciones de ChimeraX),
    first (fila del index), info (lineas de texto), dists (minimo por sonda) y copies
    ({sonda: [(cadena, min_dist)]}, para colorear o rotular cada copia por separado).
    """
    cfg = load_config(Path(config) if config else ROOT / "config" / f"{seq}.yaml")
    out = ROOT / out_root / case_id
    out.mkdir(parents=True, exist_ok=True)

    index = pd.read_csv(cfg["results_dir"] / "index.csv")
    rows = index[(index.case_id == case_id) & (index.model == 0) & (index.conc == conc)]
    if rows.empty:
        sys.exit(f"sin predicciones para {case_id} ({seq}, x{conc})")

    # --- cristal holo: cadena + ligando + residuos del sitio
    first = rows.iloc[0]
    cif = cfg["references_dir"] / f"{first.holo}.cif"
    model = st.load_structure(cif)
    chain = model[first.holo_chain]
    lig, _, _ = st.find_ligand(model, first.lig_resname, first.lig_resseq, first.holo_chain, cif_path=cif)
    if lig is None:
        sys.exit(f"ligando {first.lig_resname}{first.lig_resseq} no encontrado en {cif.name}")
    lig_xyz = st.ligand_xyz(lig)
    site = [r for r in st.site_residues(chain, lig_xyz, site_cutoff or cfg["site_cutoff"]) if r.id[0] == " "]
    prot = [r for r in chain if r.id[0] == " "]          # sin aguas ni heteroatomos sueltos
    write_pdb(model, prot + list(lig), out / "crystal.pdb")
    ref = st.seq_ca(chain)

    # --- predicciones: una por sonda, rotadas al marco del cristal
    info = [f"case_id: {case_id}", f"cristal holo: {first.holo} cadena {first.holo_chain}",
            f"ligando: {first.lig_resname}{first.lig_resseq} ({len(lig_xyz)} atomos pesados)",
            f"secuencia dada a Boltz: {seq} ({first.apo if seq == 'apo' else first.holo})",
            f"residuos del sitio ({len(site)}): " + " ".join(f"{r.resname}{r.id[1]}" for r in site), ""]
    done, dists, copies = [], {}, {}
    for probe in probes:
        r = rows[rows.probe == probe]
        if r.empty:
            info.append(f"{probe}: sin prediccion")
            continue
        r = r.iloc[0]
        m = st.load_structure(ROOT / r.pdb_path)
        mseq, mcas = st.seq_ca(st.protein_chain(m))
        sp = st.superpose(*ref, mseq, mcas, cfg["min_aligned_ca"])
        if sp is None:
            info.append(f"{probe}: superposicion fallida")
            continue
        for atom in m.get_atoms():                       # rota TODA la prediccion al marco del cristal
            atom.set_coord(atom.coord @ sp["rot"] + sp["tran"])
        probe_res = st.probe_residues(m)                 # [(cadena, residuo)]
        write_pdb(m, list(st.protein_chain(m)) + [res for _, res in probe_res], out / f"model_{probe}.pdb")
        per = [(cid, st.min_dist(np.array([a.coord for a in res if a.element != "H"]), lig_xyz))
               for cid, res in probe_res]
        d = [v for _, v in per]
        dists[probe] = min(d)
        copies[probe] = per
        info.append(f"{probe}: RMSD alineamiento {sp['rmsd']:.2f} A, identidad {sp['identity']:.2f}, "
                    f"min_dist sonda-ligando " + ", ".join(f"{v:.2f}" for v in sorted(d)) + " A")
        done.append(probe)
    (out / "info.txt").write_text("\n".join(info) + "\n")
    return dict(out=out, done=done, first=first, info=info, dists=dists, copies=copies,
                n_lig_atoms=len(lig_xyz),
                lig_sel=f"#1/{lig[0].get_parent().id}:{first.lig_resseq}",
                site_sel=f"#1/{chain.id}:" + ",".join(str(r.id[1]) for r in site))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case_id")
    ap.add_argument("--probes", nargs="+", default=["acetate", "phenol", "ethanol"])
    ap.add_argument("--seq", choices=["apo", "holo"], default="apo", help="secuencia dada a Boltz")
    ap.add_argument("--conc", type=int, default=1, help="copias de sonda")
    ap.add_argument("--out", default="results_paper/figures")
    args = ap.parse_args()

    p = prepare(args.case_id, args.probes, args.seq, args.conc, args.out)
    out, done, info = p["out"], p["done"], p["info"]
    lig_sel, site_sel = p["lig_sel"], p["site_sel"]

    # --- escena de ChimeraX: proteina predicha en cartoon, ligando del cristal de referencia
    cxc = [f"# {args.case_id} - generado por scripts/figure_case.py",
           "set bgColor white", f"open {(out / 'crystal.pdb').as_posix()} name crystal"]
    for probe in done:
        cxc.append(f"open {(out / f'model_{probe}.pdb').as_posix()} name {probe}")
    cxc += ["hide #* atoms", "hide #* cartoons", "hide #* ribbons", "hide #* surfaces",
            # contexto: la proteina predicha (primera sonda), en cartoon
            "show #2 cartoons", "color #2 #7e9ec2 cartoons", "transparency #2 78 cartoons",
            # residuos del sitio, del cristal: palitos finos pero visibles
            f"show {site_sel} atoms", f"style {site_sel} stick", f"color {site_sel} #5c6773",
            f"size {site_sel} stickRadius 0.065", f"transparency {site_sel} 0 atoms",
            # ligando del cristal: referencia, el objeto mas grueso de la escena
            f"show {lig_sel} atoms", f"style {lig_sel} stick", f"color {lig_sel} #2b2b2b",
            f"size {lig_sel} stickRadius 0.26"]
    for i, probe in enumerate(done, start=2):
        c, sel = PROBE_COLORS.get(probe, "#777777"), f"#{i}/B,C,D,E,F"
        # sondas en palito con bolita chica: dejan ver el ligando que tienen debajo
        cxc += [f"show {sel} atoms", f"style {sel} ball", f"color {sel} {c}",
                f"size {sel} ballScale 0.16 stickRadius 0.16"]
    cxc += ["lighting soft", "graphics silhouettes false",
            f"view {lig_sel} pad 0.45", "clip off",
            f"save {(out / 'figure.png').as_posix()} width 2000 supersample 3"]
    (out / "scene.cxc").write_text("\n".join(x for x in cxc if x) + "\n")

    print(f"-> {out}")
    print("\n".join(info))
    print(f"\nchimerax --offscreen --silent --exit {(out / 'scene.cxc').as_posix()}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compara donde pone Boltz la sonda con los bolsillos que encontro el MD de solvente mixto.

Para cada uno de los 28 casos apo de Set_Dinamicas, el pipeline de sitios cripticos
(Boltz/Dinamicas/results_phenol_pipeline/<PDB>/) deja dos archivos:

  minimized_system_renamed.pdb   sistema de OpenMM (proteina cadena A + fenoles de
                                 cosolvente + aguas + iones); es el MARCO de coordenadas
  pockets.csv                    bolsillos rankeados: score, centro (x,y,z), diameter_A,
                                 y 'lining' = los residuos que los tapizan

Este script:
  1. superpone la prediccion de Boltz sobre la proteina del minimizado (CA, alineamiento
     de secuencia + descarte iterativo, la misma rutina del paso 3);
  2. mide, para cada bolsillo del MD, a cuanto quedo la sonda de Boltz:
       d_center   atomo pesado mas cercano de la sonda <-> centro del bolsillo
       inside     d_center <= diameter_A / 2  (el bolsillo como esfera; grosero)
       f_lining   fraccion de los residuos que toca la sonda (<= contact_cutoff) que
                  estan en el 'lining' del bolsillo  <- la medida mas confiable, porque
                  compara conjuntos de residuos y no un punto contra otro
  3. resume por caso: el bolsillo mas cercano y el de mayor solapamiento de residuos,
     con su rank y score, mas el acierto de Boltz contra el ligando del cristal
     (de results_dinamicas) para poder cruzar los dos metodos.

  python scripts/md_pockets_compare.py
  python scripts/md_pockets_compare.py --probe phenolacetate --mol phenol

Salidas (results_dinamicas/): md_pockets.csv (caso x modelo x bolsillo),
md_pockets_summary.csv (caso x modelo).
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB.Atom import Atom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from silc_boltz import structures as st  # noqa: E402
from silc_boltz.config import load_config  # noqa: E402

SKIP = {"HOH", "WAT", "NA", "CL", "IPH", "ACT"}


def read_minimized(path):
    """Proteina del sistema de OpenMM, parseada a mano.

    No se usa Bio.PDB porque el archivo reusa los ids de cadena para el cosolvente (hay
    IPH en la cadena A con resseq 1, igual que el primer residuo de la proteina), y el
    parser los mezclaria en la misma cadena. La cadena de la proteina no siempre es la A
    (en 3F74 es la C), asi que se elige la que tiene mas aminoacidos.

    Devuelve (secuencia, CA en orden, etiquetas resname+resseq, atomos pesados por residuo,
    id de la cadena elegida).
    """
    res, order = {}, []
    for line in Path(path).read_text().splitlines():
        if line[:6] not in ("ATOM  ", "HETATM"):
            continue
        rn = line[17:20].strip()
        if rn in SKIP or not st.one_letter(rn):
            continue
        key = (line[21], line[22:27].strip())
        if key not in res:
            res[key] = dict(resname=rn, ca=None, heavy=[])
            order.append(key)
        name = line[12:16].strip()
        elem = line[76:78].strip() or name[:1]
        xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        if elem != "H":
            res[key]["heavy"].append(xyz)
        if name == "CA":
            res[key]["ca"] = xyz

    with_ca = [k for k in order if res[k]["ca"] is not None]
    if not with_ca:
        return "", np.empty((0, 3)), [], [], None
    counts = Counter(c for c, _ in with_ca)
    chain = counts.most_common(1)[0][0]
    keep = [k for k in with_ca if k[0] == chain]
    seq = "".join(st.one_letter(res[k]["resname"]) for k in keep)
    cas = np.array([res[k]["ca"] for k in keep], dtype=float)
    labels = [f"{res[k]['resname']}{k[1]}" for k in keep]
    heavy = [np.array(res[k]["heavy"], dtype=float) for k in keep]
    return seq, cas, labels, heavy, chain


def ca_atoms(cas):
    """st.superpose usa Superimposer, que pide objetos Atom de Bio.PDB en los dos lados."""
    return [Atom("CA", c, 0.0, 1.0, " ", " CA ", i, "C") for i, c in enumerate(cas)]


def superpose_to_minimized(seq_ref, ref_atoms, model, min_aligned):
    """Rota la prediccion de Boltz al marco del minimizado. Devuelve el dict de superpose."""
    mseq, mcas = st.seq_ca(st.protein_chain(model))
    sp = st.superpose(seq_ref, ref_atoms, mseq, mcas, min_aligned)
    if sp is None:
        return None
    for atom in model.get_atoms():
        atom.set_coord(atom.coord @ sp["rot"] + sp["tran"])
    return sp


def holo_ligand(row, cfg, seq_ref, ref_atoms, min_aligned):
    """Ligando del cristal holo en el marco del minimizado (paso 4).

    El sistema de MD se armo del apo, asi que para saber donde cae el sitio real hay que
    superponer la cadena del cristal HOLO sobre la proteina del minimizado (CA, la misma
    rutina) y arrastrar el ligando con esa transformacion.
    Devuelve (atomos pesados del ligando, dict de superpose, nota) o (None, None, nota).
    """
    cif = cfg["references_dir"] / f"{row.holo}.cif"
    if not cif.exists():
        return None, None, "falta el cif holo"
    model = st.load_structure(cif)
    if row.holo_chain not in model:
        return None, None, f"cadena {row.holo_chain} ausente"
    lig, _, note = st.find_ligand(model, row.lig_resname, row.lig_resseq, row.holo_chain, cif_path=cif)
    if lig is None:
        return None, None, "ligando no encontrado"
    hseq, hcas = st.seq_ca(model[row.holo_chain])
    sp = st.superpose(seq_ref, ref_atoms, hseq, hcas, min_aligned)
    if sp is None:
        return None, None, "superposicion holo fallida"
    return st.ligand_xyz(lig) @ sp["rot"] + sp["tran"], sp, note


def probe_xyz(model, mol=None, chain_mol=None):
    """Atomos pesados de la sonda. Con mol, solo las copias de esa molecula (mezclas)."""
    out = []
    for cid, res in st.probe_residues(model):
        if mol and chain_mol and chain_mol.get(cid) != mol:
            continue
        out.append(np.array([a.coord for a in res if a.element != "H"], dtype=float))
    return np.vstack(out) if out else np.empty((0, 3))


def contacts(xyz, heavy, labels, cutoff):
    """Etiquetas de los residuos del minimizado con un atomo pesado a <= cutoff de la sonda."""
    return {lab for lab, h in zip(labels, heavy)
            if len(h) and st.min_dist(h, xyz) <= cutoff}


def per_pocket(pockets, xyz, touched, lig_xyz=None, site=None):
    """Una fila por bolsillo del MD: a cuanto quedo la sonda de Boltz y, si se paso el
    ligando del cristal, a cuanto quedo el sitio real."""
    rows = []
    for p in pockets.itertuples():
        lining = {s for s in str(p.lining).split(";") if s}
        shared = touched & lining
        center = np.array([[p.x, p.y, p.z]], dtype=float)
        d = st.min_dist(xyz, center)
        r = dict(
            pocket_rank=p.pocket_rank, pocket_id=p.pocket_id, score=p.score,
            diameter_A=p.diameter_A, d_center=d, inside=d <= p.diameter_A / 2,
            n_lining=len(lining), n_contact=len(touched), n_shared=len(shared),
            f_contact_in_lining=len(shared) / len(touched) if touched else np.nan,
            f_lining_covered=len(shared) / len(lining) if lining else np.nan)
        if lig_xyz is not None:
            dl = st.min_dist(lig_xyz, center)
            sh = site & lining
            uni = site | lining
            r.update(d_center_lig=dl, inside_lig=dl <= p.diameter_A / 2,
                     n_site=len(site), n_shared_site=len(sh),
                     f_site_in_lining=len(sh) / len(site) if site else np.nan,
                     f_lining_in_site=len(sh) / len(lining) if lining else np.nan,
                     jaccard_site=len(sh) / len(uni) if uni else np.nan)
        rows.append(r)
    return pd.DataFrame(rows)


def site_cols(t, lig_xyz, site, note, rmsd, ident):
    """Columnas del paso 4: que rank le dio el MD al sitio real, y si es el mismo bolsillo
    donde Boltz puso la sonda."""
    if lig_xyz is None:
        return dict(site_status=note or "sin sitio real")
    best = t.loc[t.jaccard_site.idxmax()]                      # el bolsillo mas parecido al sitio
    near = t.loc[t.d_center_lig.idxmin()]                      # el mas cercano al ligando
    cov = t[t.f_site_in_lining >= 0.5]                         # los que cubren medio sitio o mas
    probe = t[t.f_contact_in_lining >= 0.5]
    probe_id = int(probe.loc[probe.pocket_rank.idxmin()].pocket_id) if len(probe) else None
    return dict(
        site_status="ok", site_note=note, site_align_rmsd=rmsd, site_align_identity=ident,
        n_site=int(best.n_site),
        site_rank=int(best.pocket_rank), site_jaccard=round(float(best.jaccard_site), 3),
        site_f_covered=round(float(best.f_site_in_lining), 3),
        site_rank_near=int(near.pocket_rank), site_d_center_lig=round(float(near.d_center_lig), 2),
        site_rank_cov=int(cov.pocket_rank.min()) if len(cov) else np.nan,
        same_pocket=(probe_id == int(best.pocket_id)) if probe_id is not None else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config" / "dinamicas.yaml"))
    ap.add_argument("--pipeline", default=str(ROOT / ".." / "Dinamicas" / "results_phenol_pipeline"),
                    help="carpeta con <PDB>/{pockets.csv,minimized_system_renamed.pdb}")
    ap.add_argument("--probe", default="phenol", help="corrida de Boltz a comparar")
    ap.add_argument("--mol", default=None, help="en corridas de mezcla, que molecula medir")
    ap.add_argument("--models", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out-prefix", default="md_pockets")
    ap.add_argument("--site-cutoff", type=float, default=None,
                    help="radio del sitio real (A); por defecto el site_cutoff de la config")
    ap.add_argument("--no-ligand", action="store_true",
                    help="saltear el paso 4 (no superponer el ligando del cristal holo)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    res = cfg["results_dir"]
    pipe = Path(args.pipeline).resolve()

    idx = pd.read_csv(res / "index.csv")
    runs = idx[(idx.probe == args.probe) & (idx.apo_chain == "A") & (idx.model.isin(args.models))]
    if runs.empty:
        sys.exit(f"sin corridas de {args.probe} con apo_chain A en {res}/index.csv")

    # identidad de cada copia en las corridas de mezcla (run x cadena -> molecula)
    chain_mol = {}
    if args.mol:
        mol = pd.read_csv(res / "probe_mol.csv")
        chain_mol = {(r.run, r.probe_chain): r.mol for r in mol.itertuples()}

    # acierto de Boltz contra el cristal holo, para cruzar los dos metodos
    cop = pd.read_csv(res / "probe_copies.csv")
    rr = pd.read_csv(res / "probe_runs.csv", usecols=["run", "model", "status"])
    cop = cop.merge(rr, on=["run", "model"])
    boltz = cop[cop.status == "ok"].groupby(["run", "model"], as_index=False).agg(
        min_dist_lig=("min_dist", "min"), in_site_holo=("in_site", "any"))

    rows, summary, missing = [], [], []
    for apo, g in runs.groupby("apo"):
        case = pipe / apo
        pf, mf = case / "pockets.csv", case / "minimized_system_renamed.pdb"
        if not (pf.exists() and mf.exists()):
            missing.append(apo)
            continue
        pockets = pd.read_csv(pf)
        seq_ref, cas_ref, labels, heavy, mchain = read_minimized(mf)
        if not seq_ref:
            missing.append(f"{apo} (sin proteina)")
            continue
        ref_atoms = ca_atoms(cas_ref)

        # paso 4: el sitio real (ligando del cristal holo) en el marco del minimizado
        lig_xyz = site = None
        lig_note, lig_rmsd, lig_ident = "", np.nan, np.nan
        if not args.no_ligand:
            lig_xyz, lsp, lig_note = holo_ligand(g.iloc[0], cfg, seq_ref, ref_atoms,
                                                 cfg["min_aligned_ca"])
            if lig_xyz is None:
                print(f"{apo}: sin sitio real ({lig_note})")
            else:
                site = contacts(lig_xyz, heavy, labels, args.site_cutoff or cfg["site_cutoff"])
                lig_rmsd, lig_ident = round(lsp["rmsd"], 2), round(lsp["identity"], 3)

        for r in g.sort_values("model").itertuples():
            model = st.load_structure(ROOT / r.pdb_path)
            sp = superpose_to_minimized(seq_ref, ref_atoms, model, cfg["min_aligned_ca"])
            if sp is None:
                summary.append(dict(apo=apo, case_id=r.case_id, model=r.model, status="superposicion fallida"))
                continue
            cm = {cid: chain_mol.get((r.run, cid)) for cid in {c for c, _ in st.probe_residues(model)}}
            xyz = probe_xyz(model, args.mol, cm)
            if not len(xyz):
                summary.append(dict(apo=apo, case_id=r.case_id, model=r.model, status="sin sonda"))
                continue
            touched = contacts(xyz, heavy, labels, cfg["contact_cutoff"])
            t = per_pocket(pockets, xyz, touched, lig_xyz, site)
            t.insert(0, "model", r.model)
            t.insert(0, "case_id", r.case_id)
            t.insert(0, "apo", apo)
            rows.append(t)

            near = t.loc[t.d_center.idxmin()]
            ov = t.loc[t.f_contact_in_lining.idxmax()] if t.f_contact_in_lining.notna().any() else near
            # el bolsillo MEJOR RANKEADO que coincide con la sonda: es la pregunta util,
            # porque hay 11-46 bolsillos por caso y 'el mas cercano' es ruidoso
            ins = t[t.inside]
            lin = t[t.f_contact_in_lining >= 0.5]
            r1 = t[t.pocket_rank == 1]
            b = boltz[(boltz.run == r.run) & (boltz.model == r.model)]
            summary.append(dict(
                apo=apo, case_id=r.case_id, model=r.model, status="ok",
                n_pockets=len(t), n_res_min=len(labels), min_chain=mchain,
                align_rmsd=round(sp["rmsd"], 2), align_identity=round(sp["identity"], 3),
                n_contact=len(touched),
                near_rank=int(near.pocket_rank), near_score=near.score,
                near_d_center=round(near.d_center, 2), near_inside=bool(near.inside),
                near_f_lining=round(near.f_contact_in_lining, 3) if pd.notna(near.f_contact_in_lining) else np.nan,
                best_ov_rank=int(ov.pocket_rank), best_ov_score=ov.score,
                best_ov_f_lining=round(ov.f_contact_in_lining, 3) if pd.notna(ov.f_contact_in_lining) else np.nan,
                best_ov_d_center=round(ov.d_center, 2),
                rank_inside=int(ins.pocket_rank.min()) if len(ins) else np.nan,
                rank_lining=int(lin.pocket_rank.min()) if len(lin) else np.nan,
                rank1_d_center=round(float(r1.d_center.iloc[0]), 2) if len(r1) else np.nan,
                rank1_f_lining=round(float(r1.f_contact_in_lining.iloc[0]), 3) if len(r1) else np.nan,
                **site_cols(t, lig_xyz, site, lig_note, lig_rmsd, lig_ident),
                min_dist_lig=round(float(b.min_dist_lig.iloc[0]), 2) if len(b) else np.nan,
                in_site_holo=bool(b.in_site_holo.iloc[0]) if len(b) else None))

    if missing:
        print(f"sin archivos del pipeline: {', '.join(missing)}")
    if not rows:
        sys.exit("no se pudo medir ningun caso")

    det = pd.concat(rows, ignore_index=True)
    sm = pd.DataFrame(summary)
    det.to_csv(res / f"{args.out_prefix}.csv", index=False, float_format="%.4f")
    sm.to_csv(res / f"{args.out_prefix}_summary.csv", index=False, float_format="%.4f")

    ok = sm[sm.status == "ok"]
    print(f"{ok.apo.nunique()} casos, {len(ok)} predicciones, {len(det):,} pares prediccion x bolsillo")
    print(f"RMSD de superposicion: mediana {ok.align_rmsd.median():.2f} A, "
          f"max {ok.align_rmsd.max():.2f}; identidad min {ok.align_identity.min():.3f}")
    m0 = ok[ok.model == 0]
    print(f"\n--- model 0 ({len(m0)} casos) ---")
    print(f"sonda dentro del bolsillo mas cercano: {100 * m0.near_inside.mean():.1f} %")
    print(f"distancia al centro del bolsillo mas cercano: mediana {m0.near_d_center.median():.2f} A")
    print(f"bolsillo mas cercano con rank 1: {100 * m0.near_rank.eq(1).mean():.1f} %; "
          f"rank <= 3: {100 * m0.near_rank.le(3).mean():.1f} %")
    for col, lab in (("rank_inside", "la contiene (esfera)"), ("rank_lining", "lining >= 50 % de sus contactos")):
        v = m0[col].dropna()
        print(f"mejor rank de un bolsillo que {lab}: n={len(v)}/{len(m0)}, "
              f"mediana {v.median():.0f}, rank 1 {100 * v.eq(1).mean():.1f} %, "
              f"rank <= 3 {100 * v.le(3).mean():.1f} %, rank <= 5 {100 * v.le(5).mean():.1f} %")
    print(f"bolsillo rank 1 del MD: distancia mediana a la sonda {m0.rank1_d_center.median():.1f} A, "
          f"solapamiento mediano {m0.rank1_f_lining.median():.2f}")
    sitio = m0[m0.get("site_status").eq("ok")] if "site_status" in m0 else m0.iloc[0:0]
    if len(sitio):
        print(f"\n--- paso 4: el sitio real segun el MD ({len(sitio)} casos) ---")
        print(f"superposicion del holo: RMSD mediana {sitio.site_align_rmsd.median():.2f} A, "
              f"identidad mediana {sitio.site_align_identity.median():.3f}")
        print(f"residuos del sitio real: mediana {sitio.n_site.median():.0f}")
        for col, lab in (("site_rank", "mas parecido al sitio (Jaccard)"),
                         ("site_rank_cov", "cubre >= 50 % del sitio"),
                         ("site_rank_near", "mas cercano al ligando")):
            v = sitio[col].dropna()
            print(f"rank del bolsillo {lab}: mediana {v.median():.0f}, "
                  f"rank 1 {100 * v.eq(1).mean():.1f} %, rank <= 3 {100 * v.le(3).mean():.1f} %, "
                  f"rank <= 5 {100 * v.le(5).mean():.1f} %")
        sp_ = sitio.same_pocket.dropna()
        print(f"Boltz y el MD senalan el mismo pocket_id: {100 * sp_.astype(bool).mean():.1f} % "
              f"({int(sp_.astype(bool).sum())}/{len(sp_)}) -- frágil: los bolsillos del MD se "
              f"solapan,\n  asi que dos criterios pueden elegir ids distintos en el mismo lugar "
              f"fisico; mirar min_dist_lig")

        # top-N: el modo en que se evaluan los predictores de bolsillos
        d0 = det[det.model == 0]
        n = d0.apo.nunique()
        print(f"\n--- top-N del MD: ¿esta el sitio real entre los N bolsillos mejor rankeados? ---")
        for crit, lab in ((d0.f_site_in_lining >= 0.5, "cubre >= 50 % del sitio"),
                          (d0.inside_lig, "contiene el ligando (esfera)"),
                          (d0.d_center_lig <= 5, "centro a <= 5 A del ligando")):
            best = d0[crit].groupby("apo").pocket_rank.min()
            cols = "  ".join(f"top-{k} {100 * (best <= k).sum() / n:5.1f} %" for k in (1, 3, 5, 10))
            print(f"  {lab:30s} {cols}   sin ninguno: {n - len(best)}")
        print(f"  {'Boltz, 1 copia de fenol':30s} acierto <= 2.5 A del ligando: "
              f"{100 * (m0.min_dist_lig <= 2.5).mean():.1f} %")
    print(f"\n-> {(res / f'{args.out_prefix}.csv')}\n-> {(res / f'{args.out_prefix}_summary.csv')}")


if __name__ == "__main__":
    main()

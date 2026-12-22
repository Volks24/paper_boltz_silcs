#!/usr/bin/env python3
"""Control sin sonda: ¿la sonda cambia la estructura que predice Boltz?

Set_Dinamicas tiene, para los mismos 28 apo cripticos, corridas con sonda
(`...none0` no, `...phenol1` si) y corridas de la proteina SOLA
(`Set_Dinamicas/boltz_out_proteina`, sonda `none0`). Este script las compara.

Tres medidas, por caso y por muestra de difusion:

  1. sin sonda vs con sonda, Ca de toda la proteina   -> ¿el efecto es global?
  2. sin sonda vs con sonda, solo en el sitio         -> ¿es local?
  3. distancia al cristal HOLO en el sitio, para cada una, y su diferencia
     -> ¿la sonda acerca el modelo a la conformacion holo?

El sitio son los residuos de la cadena holo con algun atomo pesado a <= site_cutoff
del ligando, mapeados a la prediccion por alineamiento de secuencia. Para (3) cada
prediccion se superpone sobre el holo por Ca de TODA la proteina, no por el sitio,
para que el numero mida el cambio del sitio y no un realineamiento local.
Backbone (N, CA, C, O) y cadena lateral se informan por separado.

  python scripts/noprobe_compare.py
  python scripts/noprobe_compare.py --probe acetate

Salida: results_dinamicas/noprobe_rmsd.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from silc_boltz import structures as st  # noqa: E402
from silc_boltz.config import load_config  # noqa: E402

BACKBONE = {"N", "CA", "C", "O"}


def res_with_ca(chain):
    """Residuos aminoacidicos con CA, en orden, y su secuencia."""
    rs = [r for r in chain if st.one_letter(r.resname) and "CA" in r]
    return "".join(st.one_letter(r.resname) for r in rs), rs


def align_map(seq_a, seq_b):
    """{indice en a: indice en b} de las posiciones alineadas (alineamiento global)."""
    aln = st.ALIGNER.align(seq_a, seq_b)[0]
    m = {}
    for (a0, a1), (b0, b1) in zip(aln.aligned[0], aln.aligned[1]):
        for k in range(a1 - a0):
            m[a0 + k] = b0 + k
    return m


def fit(ref_seq, ref_rs, mob_seq, mob_rs, model, min_aligned):
    """Superpone la prediccion (model) sobre la referencia por Ca de toda la proteina."""
    sp = st.superpose(ref_seq, [r["CA"] for r in ref_rs], mob_seq, [r["CA"] for r in mob_rs],
                      min_aligned)
    if sp is None:
        return None
    for atom in model.get_atoms():
        atom.set_coord(atom.coord @ sp["rot"] + sp["tran"])
    return sp


def rmsd(a, b):
    return float(np.sqrt(((a - b) ** 2).sum(axis=1).mean())) if len(a) else np.nan


def paired_atoms(ra, rb, which):
    """Coordenadas de los atomos homonimos de dos residuos del mismo aminoacido."""
    if st.one_letter(ra.resname) != st.one_letter(rb.resname):
        return None, None
    names = [a.get_id() for a in ra if a.element != "H"
             and ((a.get_id() in BACKBONE) if which == "bb" else (a.get_id() not in BACKBONE))]
    names = [n for n in names if n in rb]
    if not names:
        return None, None
    return (np.array([ra[n].coord for n in names]), np.array([rb[n].coord for n in names]))


def collect(pairs, which):
    a, b = [], []
    for ra, rb in pairs:
        xa, xb = paired_atoms(ra, rb, which)
        if xa is not None:
            a.append(xa)
            b.append(xb)
    return (np.vstack(a), np.vstack(b)) if a else (np.empty((0, 3)), np.empty((0, 3)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config" / "dinamicas.yaml"))
    ap.add_argument("--noprobe-root", default=str(ROOT / "Set_Dinamicas" / "boltz_out_proteina"))
    ap.add_argument("--probe", default="phenol")
    ap.add_argument("--models", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="noprobe_rmsd.csv")
    args = ap.parse_args()

    cfg = load_config(args.config)
    res = cfg["results_dir"]
    idx = pd.read_csv(res / "index.csv")
    runs = idx[(idx.probe == args.probe) & (idx.apo_chain == "A") & (idx.model.isin(args.models))]

    # las corridas sin sonda no estan en index.csv: se buscan por case_id en el arbol
    npaths = {}
    for p in Path(args.noprobe_root).glob("*/predictions/*/*_model_*.pdb"):
        run = p.parent.name
        case = run.rsplit("_apo_", 1)[0]
        npaths[(case, int(p.stem.rsplit("_model_", 1)[1]))] = p

    rows, skip = [], []
    for case, g in runs.groupby("case_id"):
        r0 = g.iloc[0]
        cif = cfg["references_dir"] / f"{r0.holo}.cif"
        holo = st.load_structure(cif)
        if r0.holo_chain not in holo:
            skip.append(f"{case}: cadena holo {r0.holo_chain} ausente")
            continue
        lig, _, _ = st.find_ligand(holo, r0.lig_resname, r0.lig_resseq, r0.holo_chain, cif_path=cif)
        if lig is None:
            skip.append(f"{case}: ligando no encontrado")
            continue
        lig_xyz = st.ligand_xyz(lig)
        hseq, hres = res_with_ca(holo[r0.holo_chain])
        site_ix = {i for i, r in enumerate(hres)
                   if len(st.heavy_xyz(r)) and st.min_dist(st.heavy_xyz(r), lig_xyz) <= cfg["site_cutoff"]}

        for r in g.sort_values("model").itertuples():
            key = (case, r.model)
            if key not in npaths:
                skip.append(f"{case} m{r.model}: sin corrida sin sonda")
                continue
            mp = st.load_structure(ROOT / r.pdb_path)       # con sonda
            mn = st.load_structure(npaths[key])             # sin sonda
            pseq, pres = res_with_ca(st.protein_chain(mp))
            nseq, nres = res_with_ca(st.protein_chain(mn))

            # --- (1) y (2): sin sonda superpuesta sobre la con sonda
            spc = fit(pseq, pres, nseq, nres, mn, cfg["min_aligned_ca"])
            if spc is None:
                skip.append(f"{case} m{r.model}: superposicion sonda/sin sonda fallida")
                continue
            pn = align_map(pseq, nseq)
            pairs_all = [(pres[i], nres[j]) for i, j in pn.items()]
            ca_all = rmsd(np.array([a["CA"].coord for a, _ in pairs_all]),
                          np.array([b["CA"].coord for _, b in pairs_all]))
            ph = align_map(pseq, hseq)                       # prediccion -> holo
            site_p = {i for i, j in ph.items() if j in site_ix}
            pairs_site = [(pres[i], nres[pn[i]]) for i in sorted(site_p) if i in pn]
            ca_site = rmsd(np.array([a["CA"].coord for a, _ in pairs_site]),
                           np.array([b["CA"].coord for _, b in pairs_site]))
            sc_site = rmsd(*collect(pairs_site, "sc"))

            # --- (3) cada prediccion contra el cristal holo, superpuesta por Ca global
            d = {}
            for tag, mdl, seq, rs in (("probe", mp, pseq, pres), ("none", mn, nseq, nres)):
                sp = fit(hseq, hres, seq, rs, mdl, cfg["min_aligned_ca"])
                if sp is None:
                    d = None
                    break
                m = align_map(seq, hseq)
                pr = [(rs[i], hres[j]) for i, j in m.items() if j in site_ix]
                d[tag] = dict(bb=rmsd(*collect(pr, "bb")), sc=rmsd(*collect(pr, "sc")),
                              ca=rmsd(np.array([a["CA"].coord for a, _ in pr]),
                                      np.array([b["CA"].coord for _, b in pr])),
                              n=len(pr), rmsd_fit=sp["rmsd"])
            if d is None:
                skip.append(f"{case} m{r.model}: superposicion contra holo fallida")
                continue

            rows.append(dict(
                case_id=case, apo=r.apo, holo=r.holo, model=r.model,
                n_res=len(pairs_all), n_site=len(pairs_site),
                rmsd_all_ca=ca_all, rmsd_site_ca=ca_site, rmsd_site_sc=sc_site,
                holo_ca_probe=d["probe"]["ca"], holo_ca_none=d["none"]["ca"],
                holo_bb_probe=d["probe"]["bb"], holo_bb_none=d["none"]["bb"],
                holo_sc_probe=d["probe"]["sc"], holo_sc_none=d["none"]["sc"],
                n_site_holo=d["probe"]["n"]))

    for s in skip:
        print(s)
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("sin resultados")
    # ¿acerto la sonda? sale del pipeline, para partir los casos
    cop = pd.read_csv(res / "probe_copies.csv")
    rr = pd.read_csv(res / "probe_runs.csv", usecols=["run", "model", "status", "case_id", "probe"])
    c = cop.merge(rr, on=["run", "model"])
    c = c[(c.status == "ok") & (c.probe == args.probe)]
    hit = c.groupby(["case_id", "model"], as_index=False).min_dist.min()
    df = df.merge(hit, on=["case_id", "model"], how="left")
    df["hit"] = df.min_dist <= cfg["hit_cutoff_main"]
    df["d_holo_ca"] = df.holo_ca_none - df.holo_ca_probe     # > 0 = la sonda acerca al holo
    df["d_holo_sc"] = df.holo_sc_none - df.holo_sc_probe
    df.to_csv(res / args.out, index=False, float_format="%.4f")

    m0 = df[df.model == 0]
    print(f"\n{len(df)} predicciones, {df.case_id.nunique()} casos "
          f"({len(m0)} en la muestra 0)\n")
    print("--- 1 y 2: sin sonda vs con sonda (muestra 0) ---")
    for col, lab in (("rmsd_all_ca", "Ca, toda la proteina"), ("rmsd_site_ca", "Ca, solo el sitio"),
                     ("rmsd_site_sc", "cadena lateral, solo el sitio")):
        print(f"  {lab:30s} mediana {m0[col].median():5.2f} A   "
              f"rango {m0[col].min():.2f}-{m0[col].max():.2f}")
    print("\n--- 3: RMSD al cristal holo en el sitio (muestra 0) ---")
    for a, b, lab in (("holo_ca_probe", "holo_ca_none", "Ca"),
                      ("holo_bb_probe", "holo_bb_none", "backbone"),
                      ("holo_sc_probe", "holo_sc_none", "cadena lateral")):
        print(f"  {lab:16s} con sonda {m0[a].median():5.2f}   sin sonda {m0[b].median():5.2f}   "
              f"mejora mediana {(m0[b] - m0[a]).median():+5.3f} A   "
              f"casos que mejoran {int((m0[b] > m0[a]).sum())}/{len(m0)}")
    print("\n--- 3 partido segun si la sonda acerto ---")
    for h, g in m0.groupby("hit"):
        print(f"  acierto={h} (n={len(g)}): Ca {(g.holo_ca_none - g.holo_ca_probe).median():+.3f}   "
              f"cadena lateral {(g.holo_sc_none - g.holo_sc_probe).median():+.3f} A   "
              f"mejoran {int((g.holo_sc_none > g.holo_sc_probe).sum())}/{len(g)}")
    print(f"\n-> {(res / args.out)}")


if __name__ == "__main__":
    main()

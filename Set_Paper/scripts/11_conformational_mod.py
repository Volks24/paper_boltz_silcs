#!/usr/bin/env python3
"""Cuanto se parece el modelo al cristal holo y cuanto al apo, cuando la sonda encuentra el sitio.

Rehace el analisis de las Tablas S7 y S8 del SI enviado (y del parrafo conformacional de la Discussion).
OJO: los archivos de salida conservan los nombres tableS8_/tableS9_ de una numeracion
anterior del SI; ver TABLES.md.

VERSION ALINEADA con el analisis de Clasificacion_nueva/tablas_apo_holo_sonda: mismos modelos, mismos calculos y
mismos numeros. La version anterior quedo en 11_conformational_original.py. Cambios respecto de esa version:
   1. modelos: los 5 modelos de cada corrida x1 (antes solo el modelo 0), entradas apo y holo, sin el QC extra
      (lig_match / align_rmsd / seq_identity); seleccion con pocket_all_predictions de scripts/09 y la distancia
      sonda-ligando de ROC_scripts_juanma/results_{apo,holo}/probe_runs.csv (corridas _x1);
   2. sistemas: solo los que tienen TODAS las sondas pedidas (etanol y fenol: los mismos sistemas en las dos);
   3. bolsillo: residuos holo con algun atomo pesado a <= 7 A del CENTRO DE MASA del ligando, como dice Methods
      (antes: distancia minima a cualquier atomo del ligando);
   4. correspondencia: pocket_sequence_mapping (scripts/09) de la cadena holo al apo y al modelo; solo residuos
      presentes en los tres con el mismo tipo; minimo 30;
   5. superposicion: un Kabsch robusto por cada par (modelo->holo, modelo->apo, apo->holo) sobre los CA de esos
      residuos (antes: un unico marco holo con st.superpose sobre toda la cadena);
   6. atomos: los MISMOS para d_holo y d_apo (interseccion de los tres), con simetria (pocket_atom_comparison);
   7. angulos: fast_angles (mismas definiciones que pocket_residue_angles de scripts/09); chi1 solo en residuos con
      chi1 definido en los tres; phi/psi con pocket_angle_delta;
   8. promedio: primero las distancias de los modelos de cada sistema y sonda, despues el % (antes al reves);
   9. linea de base apo vs holo: sobre los mismos residuos que cada modelo, promediada igual que el modelo;
  10. estadistica: sin minimo de n por celda (antes se omitian celdas con < 8 sistemas o < 6 valores).

Cuatro medidas, contra el holo (d_holo) y contra el apo (d_apo), en el bolsillo:
  bb        RMSD de los atomos de backbone
  sc        RMSD de los atomos pesados de cadena lateral, con intercambio simetrico
  chi1      diferencia absoluta media de chi1 (circular, 0-180 grados, Pro excluida)
  phipsi    desviacion absoluta media de phi y psi (circular)

Cercania relativa al holo:  (d_apo - d_holo) / max(d_apo, d_holo) * 100, por sistema y sonda.
Positivo = el modelo se parece mas al holo. Combinado = promedio con peso igual de RMSD (bb y sc promediados), chi1 y
phi/psi. Mediana y rango intercuartil entre sistemas, Wilcoxon de una muestra contra 0.

  python scripts/11_conformational.py                    # etanol y fenol, como el paper
  python scripts/11_conformational.py --old              # control: clasificacion vieja
  python scripts/11_conformational.py --probes all       # todas las sondas (sistemas con las 8)
  python scripts/11_conformational.py --limit-cases 20   # prueba rapida
  python scripts/11_conformational.py --reuse            # no recalcular: reagrupar conformational_per_model.csv
Rutas (por defecto, la estructura del repo; se pueden cambiar): --set-replicas, --probe-runs-dir, --clasificacion, --out

Salidas (Set_Paper/results_paper/):
  conformational_per_model.csv    una fila por modelo (crudo, para reagrupar sin recalcular)
  conformational_per_system.csv   una fila por sistema y sonda (distancias medias, % relativo, linea de base)
  tableS8_conformational_shift.csv / tableS8_numeric.csv
  tableS9_absolute_deviation.csv  / tableS9_numeric.csv
"""
import argparse
import importlib.util
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore", "Mean of empty slice")
PAPER = Path(__file__).resolve().parents[1]
REPL = PAPER.parent / "Set_Replicas"
NEW_CLS = PAPER / "clasification" / "resumen_sistemas_clasificacion_Dic.csv"
OLD_CLS = REPL / "clasification" / "resumen_sistemas_clasificacion(2).csv"
POCKETS = ["rigid", "flexible", "cryptic"]
LABELS = {"rigid": "Rigid", "flexible": "Flexible", "cryptic": "Cryptic", "all": "All pockets"}
ALL_PROBES = ["acetamide", "acetate", "acetonitrile", "benzene", "ethanol", "isopropanol", "methylammonium", "phenol"]
CUT = 2.5          # A, sonda-ligando
POCKET_CUT = 7.0   # A, desde el centro de masa del ligando
MIN_RES = 30
PAIRS = ("PH", "PA", "AH")   # modelo-holo, modelo-apo, apo-holo
MEAS = ("bb", "sc", "chi1", "phipsi")
OUT = PAPER / "results_paper"

# Funciones base del proyecto; se cargan en load_project() segun --set-replicas.
CP = S9 = st = REFS = OK = None


def load_project(repl):
    """Mismas funciones que usa el analisis de tablas_apo_holo_sonda (no se modifican)."""
    global CP, S9, st, REFS, OK
    spec = importlib.util.spec_from_file_location("cp", repl / "results_conformation_switch_proteina/calcular_proteina.py")
    CP = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(CP)
    S9, st, REFS, OK = CP.S9, CP.st, CP.REFS, CP.OK


# ------------------------------------------------------------------ geometria
def robust_fit(mov, ref, cycles=5, cutoff=2.0):
    """Kabsch robusto: 5 ciclos, descarta pares a > max(2 A, 2 RMSD), minimo 30."""
    keep = np.ones(len(ref), bool)
    for _ in range(cycles):
        rot, tran = st._kabsch(mov[keep], ref[keep])
        d = np.linalg.norm(mov @ rot + tran - ref, axis=1)
        rmsd = float(np.sqrt(np.mean(d[keep] ** 2)))
        new = d <= max(cutoff, 2 * rmsd)
        if new.sum() < 30 or (new == keep).all():
            break
        keep = new
    rot, tran = st._kabsch(mov[keep], ref[keep])
    return dict(rot=rot, tran=tran)


def trimmed(res, names):
    c = res.copy()
    for n in list(c.child_dict):
        if n not in names:
            c.detach_child(n)
    return c


def circ_abs(a, b):
    """Diferencia absoluta de angulos en grados, por el camino corto (0-180)."""
    if not (np.isfinite(a) and np.isfinite(b)):
        return np.nan
    return abs((a - b + 180) % 360 - 180)


# ------------------------------------------------------------------ medidas por caso
def process_case(job):
    case, rows = job
    out = []
    try:
        hp, ap = REFS / f"{case['holo'].upper()}.cif", REFS / f"{case['apo'].upper()}.cif"
        hm = st.load_structure(hp)
        hc, ac = hm[case["holo_chain"]], st.load_structure(ap)[case["apo_chain"]]
        lig, _, match = st.find_ligand(hm, case["lig_resname"], int(case["lig_resseq"]), case["holo_chain"], cif_path=hp)
        if match not in OK:
            raise ValueError("Ligando Holo ambiguo")
        amap, _ = S9.pocket_sequence_mapping(hc, ac, require_fit_qc=False)
        hres = [r for r in hc if st.is_aa(r) or st.is_modified_aa(r)]
        ares = [r for r in ac if st.is_aa(r) or st.is_modified_aa(r)]
        hidx, aidx = {r.id: k for k, r in enumerate(hres)}, {r.id: k for k, r in enumerate(ares)}
        latoms = [a for r in lig for a in r if a.element not in ("H", "D")]
        mass = np.array([a.mass for a in latoms], float)
        com = (np.array([a.coord for a in latoms], float) * mass[:, None]).sum(0) / mass.sum()
        pocket = {r.id for r in hres
                  if len(st.heavy_xyz(r)) and np.linalg.norm(st.heavy_xyz(r) - com, axis=1).min() <= POCKET_CUT}
        HA = {h.id: CP.fast_angles(hres, hidx[h.id]) for h in hres}
    except Exception as e:  # noqa: BLE001
        return [dict(r, status="reference_error", error=str(e)[:200]) for r in rows]
    for r in rows:
        rec = dict(r, status="ok")
        try:
            pc = st.protein_chain(st.load_structure(r["pdb_path"]))
            pmap, _ = S9.pocket_sequence_mapping(hc, pc, require_fit_qc=False)
            pres = [x for x in pc if st.is_aa(x) or st.is_modified_aa(x)]
            pidx = {x.id: k for k, x in enumerate(pres)}
            # solo residuos presentes en los TRES y del mismo tipo
            tri = []
            for h in hres:
                a, p = amap.get(h.id), pmap.get(h.id)
                if (a is None or p is None or "CA" not in h or "CA" not in a or "CA" not in p
                        or not h.resname == a.resname == p.resname):
                    continue
                tri.append((h, a, p))
            if len(tri) < MIN_RES:
                raise ValueError(f"menos de {MIN_RES} residuos comunes")
            ca = {k: np.array([t[i]["CA"].coord for t in tri], float) for i, k in enumerate("HAP")}
            fits = {"PH": robust_fit(ca["P"], ca["H"]), "PA": robust_fit(ca["P"], ca["A"]), "AH": robust_fit(ca["A"], ca["H"])}
            sse = {(k, pr): 0.0 for k in ("bb", "sc") for pr in PAIRS}
            nat = {(k, pr): 0 for k in ("bb", "sc") for pr in PAIRS}
            dang = {pr: [] for pr in PAIRS}
            dchi = {pr: [] for pr in PAIRS}
            for h, a, p in tri:
                if h.id not in pocket:
                    continue
                names = ({x.name for x in st.heavy_atoms(h)} & {x.name for x in st.heavy_atoms(a)}
                         & {x.name for x in st.heavy_atoms(p)})
                T = {"H": trimmed(h, names), "A": trimmed(a, names), "P": trimmed(p, names)}
                A = {"H": HA[h.id], "A": CP.fast_angles(ares, aidx[a.id]), "P": CP.fast_angles(pres, pidx[p.id])}
                for pr, f in fits.items():
                    mov, ref = pr[0], pr[1]
                    c = S9.pocket_atom_comparison(T[ref], T[mov], f)
                    for k, kind in (("bb", "backbone"), ("sc", "sidechain")):
                        sse[(k, pr)] += c[kind + "_sse"]
                        nat[(k, pr)] += c[kind + "_n_atoms"]
                    dang[pr] += [v for v in (S9.pocket_angle_delta(A[ref][x], A[mov][x]) for x in ("phi", "psi"))
                                 if np.isfinite(v)]
                if h.resname != "PRO":
                    d = {pr: circ_abs(A[pr[0]]["chi1"], A[pr[1]]["chi1"]) for pr in PAIRS}
                    if all(np.isfinite(d[pr]) for pr in PAIRS):
                        for pr in PAIRS:
                            dchi[pr].append(d[pr])
            for pr in PAIRS:
                for k in ("bb", "sc"):
                    n = nat[(k, pr)]
                    rec[f"{k}_{pr}"] = np.sqrt(sse[(k, pr)] / n) if n else np.nan
                rec[f"chi1_{pr}"] = float(np.mean(dchi[pr])) if dchi[pr] else np.nan
                rec[f"phipsi_{pr}"] = float(np.mean(dang[pr])) if dang[pr] else np.nan
            rec["n_res"] = len(tri)
            rec["n_site"] = sum(h.id in pocket for h, _, _ in tri)
            rec["n_chi1"] = len(dchi["PH"])
            if rec["n_site"] < 3 or rec["n_chi1"] < 3:
                rec["status"] = "pocket_too_small"
        except Exception as e:  # noqa: BLE001
            rec.update(status="error", error=str(e)[:200])
        out.append(rec)
    return out


# ------------------------------------------------------------------ seleccion de modelos
def select(repl, probe_runs_dir, probes, limit):
    """x1, los 5 modelos, entradas apo y holo, con la sonda a <= 2,5 A del ligando."""
    inv = pd.read_csv(repl / "results_apo_holo_interaction_pipeline/inventory.csv", low_memory=False)
    lab = pd.read_csv(repl / "results_confidence_interactions/predictions_labeled.csv", low_memory=False)
    runs = pd.concat([pd.read_csv(probe_runs_dir / f"results_{s}/probe_runs.csv",
                                  usecols=["run", "model", "best_min_dist"], low_memory=False) for s in ("apo", "holo")])
    sel = S9.pocket_all_predictions(inv, lab, probes).merge(runs, on=["run", "model"], how="inner")
    sel = sel[sel.best_min_dist <= CUT]
    if limit:
        sel = sel[sel.case_id.isin(sorted(sel.case_id.unique())[:limit])]
    return sel


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", action="store_true", help="agrupar con la clasificacion vieja")
    ap.add_argument("--probes", default="ethanol,phenol",
                    help="sondas separadas por coma, o 'all' (default: ethanol,phenol)")
    ap.add_argument("--limit-cases", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reuse", action="store_true",
                    help="no recalcular: leer conformational_per_model.csv y solo reagrupar")
    ap.add_argument("--set-replicas", type=Path, default=REPL)
    ap.add_argument("--probe-runs-dir", type=Path, default=None,
                    help="carpeta con results_{apo,holo}/probe_runs.csv (default: <set-replicas>/../ROC_scripts_juanma)")
    ap.add_argument("--clasificacion", type=Path, default=None, help="CSV con system,classification")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    load_project(args.set_replicas)
    args.out.mkdir(parents=True, exist_ok=True)
    per_model = args.out / "conformational_per_model.csv"
    probes = ALL_PROBES if args.probes == "all" else [p.strip() for p in args.probes.split(",")]

    if args.reuse and per_model.exists():
        preds = pd.read_csv(per_model)
    else:
        prd = args.probe_runs_dir or args.set_replicas.parent / "ROC_scripts_juanma"
        sel = select(args.set_replicas, prd, probes, args.limit_cases)
        print(f"modelos seleccionados: {len(sel)}  sistemas: {sel.case_id.nunique()}")
        meta = ["case_id", "apo", "apo_chain", "holo", "holo_chain", "lig_resname", "lig_resseq"]
        cols = ["case_id", "probe", "state", "model", "group_id", "run", "pdb_path", "best_min_dist"]
        groups = [(g.iloc[0][meta].to_dict(), g[cols].to_dict("records")) for _, g in sel.groupby("case_id", sort=True)]
        pr = []
        with ProcessPoolExecutor(args.workers) as ex:
            for b in tqdm(ex.map(process_case, groups, chunksize=1), total=len(groups), unit="caso"):
                pr += b
        preds = pd.DataFrame(pr)
        preds.to_csv(per_model, index=False)
        print(f"modelos: {len(preds)}  {preds.status.value_counts().to_dict()}")

    report(preds, probes, args)


def report(preds, probes, args):
    from scipy.stats import wilcoxon
    cls_path = args.clasificacion or (OLD_CLS if args.old else NEW_CLS)
    cls = pd.read_csv(cls_path, usecols=["system", "classification"]).set_index("system").classification
    print(f"clasificacion: {cls_path}")

    # por sistema y sonda: media de las distancias de sus modelos, despues el %
    p = preds[preds.status.eq("ok")]
    num = [f"{k}_{pr}" for k in MEAS for pr in PAIRS]
    g = p.groupby(["case_id", "probe"])
    S = g[num].mean().join(g.size().rename("n_models")).reset_index()
    for k in MEAS:
        a, h = S[f"{k}_PA"].to_numpy(float), S[f"{k}_PH"].to_numpy(float)
        mx = np.maximum(a, h)
        r = np.where(mx > 0, 100 * (a - h) / np.where(mx > 0, mx, 1), 0.0)
        S[f"rel_{k}"] = np.where(np.isfinite(a) & np.isfinite(h), r, np.nan)
    S["rel_combined"] = pd.concat([(S.rel_bb + S.rel_sc) / 2, S.rel_chi1, S.rel_phipsi], axis=1).mean(axis=1, skipna=False)

    # mismos sistemas en todas las sondas pedidas + tipo de bolsillo
    both = S.groupby("case_id").probe.nunique().loc[lambda s: s == len(probes)].index
    S = S[S.case_id.isin(both)].copy()
    S["pocket"] = S.case_id.map(cls)
    S = S[S.pocket.isin(POCKETS)].reset_index(drop=True)
    if not (args.old or args.limit_cases):
        S.to_csv(args.out / "conformational_per_system.csv", index=False)
    print(f"sistemas con {'+'.join(probes)}: {S.case_id.nunique()}  "
          f"{S.drop_duplicates('case_id').pocket.value_counts().to_dict()}")
    grp = lambda pk, pr: S[(S.probe == pr) & ((S.pocket == pk) if pk != "all" else True)]

    print("\n" + "=" * 78)
    print("TABLA S8  cercania relativa al holo (%)  ·  clasificacion " + ("VIEJA" if args.old else "NUEVA"))
    print("=" * 78)
    keys = ["rel_combined", "rel_bb", "rel_sc", "rel_chi1", "rel_phipsi"]
    rows, num_rows = {}, []
    for pk in POCKETS + ["all"]:
        for pr in probes:
            x = grp(pk, pr)
            if not len(x):
                continue
            cell = {"n": len(x)}
            for k in keys:
                v = x[k].dropna()
                pv = wilcoxon(v).pvalue if (v != 0).sum() > 0 else 1.0
                q1, md, q3 = v.quantile([0.25, 0.5, 0.75])
                star = "***" if pv < 1e-3 else "**" if pv < 1e-2 else "*" if pv < 0.05 else ""
                cell[k] = f"{md:+.1f} [{q1:+.0f},{q3:+.0f}]{star}"
                num_rows.append(dict(pocket=pk, probe=pr, metric=k, n_systems=len(v), median=md, q25=q1, q75=q3,
                                     mean=v.mean(), wilcoxon_p=pv))
            rows[(LABELS[pk], pr.capitalize())] = cell
    s8 = pd.DataFrame(rows).T
    s8.columns = ["n", "Combined", "Backbone", "Side chains", "χ1", "φ/ψ"]
    print(s8.to_string())

    print("\n" + "=" * 78)
    print("TABLA S9  desviacion absoluta contra el holo: mediana [IQR] · media ± SD")
    print("=" * 78)
    UNITS = {"bb": ("Backbone (Å)", 2), "sc": ("Side chains (Å)", 2), "chi1": ("χ1 (°)", 1), "phipsi": ("φ/ψ (°)", 1)}
    rows, num9 = {}, []
    for pk in POCKETS + ["all"]:
        for pr in probes:
            x = grp(pk, pr)
            if not len(x):
                continue
            cell = {"n": len(x)}
            for k, (lab, d) in UNITS.items():
                v, c = x[f"{k}_PH"], x[f"{k}_AH"]
                cell[lab] = f"{v.median():.{d}f} [{v.quantile(.25):.{d}f}–{v.quantile(.75):.{d}f}] · {v.mean():.{d}f} ± {v.std():.{d}f}"
                num9.append(dict(pocket=pk, probe=pr, metric=k, n_systems=len(x), median_to_holo=v.median(),
                                 q25_to_holo=v.quantile(.25), q75_to_holo=v.quantile(.75), mean_to_holo=v.mean(),
                                 sd_to_holo=v.std(), median_apo_vs_holo_crystals=c.median(),
                                 mean_apo_vs_holo_crystals=c.mean()))
            rows[(LABELS[pk], pr.capitalize())] = cell
    s9 = pd.DataFrame(rows).T
    print(s9.to_string())

    print("\nLINEA DE BASE cristal apo vs holo (mediana entre sistemas, bolsillo, mismos residuos que los modelos):")
    for pk in POCKETS + ["all"]:
        for pr in probes:
            x = grp(pk, pr)
            if len(x):
                print(f"  {LABELS[pk]:12s} {pr:8s} n={len(x):4d}  bb {x.bb_AH.median():.2f} Å   sc {x.sc_AH.median():.2f} Å   "
                      f"χ1 {x.chi1_AH.median():.1f}°   φ/ψ {x.phipsi_AH.median():.1f}°")

    if args.old or args.limit_cases:
        print("\n(control o prueba: no se escriben tablas)")
        return
    s8.to_csv(args.out / "tableS8_conformational_shift.csv")
    pd.DataFrame(num_rows).to_csv(args.out / "tableS8_numeric.csv", index=False)
    s9.to_csv(args.out / "tableS9_absolute_deviation.csv")
    pd.DataFrame(num9).to_csv(args.out / "tableS9_numeric.csv", index=False)
    print(f"\n-> {args.out}/tableS8_conformational_shift.csv (+ tableS8_numeric.csv)")
    print(f"-> {args.out}/tableS9_absolute_deviation.csv (+ tableS9_numeric.csv)")


if __name__ == "__main__":
    main()

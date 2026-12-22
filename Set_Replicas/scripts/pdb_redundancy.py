#!/usr/bin/env python3
"""¿El parecido al holo y los aciertos dependen de cuanto vio Boltz-2 cada proteina en el PDB?

Todos los cristales del set son anteriores al corte de entrenamiento de Boltz-2 (PDB liberado antes
del 2023-06-01), asi que no se puede separar por fecha. Como aproximacion, para cada caso se cuenta
en el PDB anterior al corte (RCSB Search API):
  n_total     entradas de la proteina (UniProt del cristal holo)
  n_with_lig  entradas de la proteina con el mismo ligando del caso (comp_id del nombre del caso)
  n_no_np     entradas de la proteina sin ninguna entidad no polimerica (aprox. apo "limpia")
Si la preferencia por el holo fuera memorizacion, deberia crecer con n_with_lig.

Usa data/pdb_dates.csv (UniProt de cada cristal) y deja los conteos en
data/pdb_redundancy_cases.csv (cache: no repite consultas ya hechas).

Analisis por set (results_{apo,holo}/memorization/), muestra 0 de Boltz:
  conformation_by_redundancy.csv  casos con cristales apo y holo distintos (CA del bolsillo >= 1 A):
                                  % mas parecidas al holo y posicion mediana, por intervalo de conteo
  hits_by_redundancy.csv          % de predicciones con la sonda <= 2.5 A del ligando, por intervalo
  correlations.csv                Spearman por caso entre conteos y parecido al holo / acierto
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
CUTOFF = "2023-06-01"
SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
CACHE = ROOT / "data" / "pdb_redundancy_cases.csv"
MIN_XTAL_DIFF = 1.0
HIT = 2.5
BINS = {"n_with_lig": [0, 1, 5, 20, np.inf], "n_total": [0, 5, 20, 100, np.inf]}
LABELS = {"n_with_lig": ["1", "2–5", "6–20", ">20"], "n_total": ["≤5", "6–20", "21–100", ">100"]}


def count(extra):
    nodes = [{"type": "terminal", "service": "text", "parameters": p} for p in extra + [
        {"attribute": "rcsb_accession_info.initial_release_date", "operator": "less", "value": CUTOFF}]]
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": nodes}, "return_type": "entry",
         "request_options": {"return_counts": True}}
    for _ in range(4):
        try:
            r = requests.post(SEARCH, json=q, timeout=60)
            if r.status_code == 204:
                return 0
            if r.ok:
                return r.json().get("total_count", 0)
        except requests.RequestException:
            pass
    return np.nan


def uni(u):
    return [{"attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
             "operator": "exact_match", "value": u}]


def update_dates(ids):
    """Agrega a data/pdb_dates.csv (fechas y UniProt, RCSB GraphQL) los cristales que falten."""
    path = ROOT / "data" / "pdb_dates.csv"
    old = pd.read_csv(path, keep_default_na=False) if path.exists() else pd.DataFrame(columns=["pdb_id"])
    todo = sorted(set(ids) - set(old.pdb_id))
    q = ("query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id rcsb_accession_info{deposit_date "
         "initial_release_date} polymer_entities{rcsb_polymer_entity_container_identifiers{uniprot_ids}}}}")
    rows = []
    for k in range(0, len(todo), 200):
        r = requests.post("https://data.rcsb.org/graphql", json={"query": q, "variables": {"ids": todo[k:k + 200]}},
                          timeout=120)
        r.raise_for_status()
        for e in r.json()["data"]["entries"]:
            u = sorted({x for p in (e["polymer_entities"] or [])
                        for x in ((p["rcsb_polymer_entity_container_identifiers"] or {}).get("uniprot_ids") or [])})
            a = e["rcsb_accession_info"]
            rows.append(dict(pdb_id=e["rcsb_id"], deposit_date=a["deposit_date"][:10],
                             release_date=a["initial_release_date"][:10], uniprot=" ".join(u)))
    if rows:
        new = pd.DataFrame(rows)
        late = new[new.release_date >= CUTOFF].pdb_id.tolist()
        print(f"fechas nuevas: {len(new)} cristales; liberados despues del corte: {late or 'ninguno'}")
        pd.concat([old, new]).sort_values("pdb_id").to_csv(path, index=False)


def fetch(cases):
    """cases: case_id, holo, apo, lig. Devuelve conteos por caso (con cache)."""
    update_dates(set(cases.holo) | set(cases.apo))
    dates = pd.read_csv(ROOT / "data" / "pdb_dates.csv", keep_default_na=False).set_index("pdb_id").uniprot
    cases = cases.copy()

    def pick_uniprot(h, a):
        hu, au = dates.get(h, "").split(), dates.get(a, "").split()
        shared = [u for u in hu if u in au]
        return (shared or hu or [""])[0]

    cases["uniprot"] = [pick_uniprot(h, a) for h, a in zip(cases.holo, cases.apo)]
    old = pd.read_csv(CACHE) if CACHE.exists() else pd.DataFrame(columns=["case_id"])
    todo = cases[~cases.case_id.isin(old.case_id) & cases.uniprot.ne("")]
    if len(todo):
        unis = sorted(set(todo.uniprot))
        pairs = sorted(set(zip(todo.uniprot, todo.lig)))
        with ThreadPoolExecutor(6) as ex:
            tot = dict(zip(unis, ex.map(lambda u: count(uni(u)), unis)))
            nonp = dict(zip(unis, ex.map(lambda u: count(uni(u) + [
                {"attribute": "rcsb_entry_info.nonpolymer_entity_count", "operator": "equals", "value": 0}]), unis)))
            wl = dict(zip(pairs, ex.map(lambda p: count(uni(p[0]) + [
                {"attribute": "rcsb_nonpolymer_entity_container_identifiers.nonpolymer_comp_id",
                 "operator": "exact_match", "value": p[1]}]), pairs)))
        new = todo.assign(n_total=todo.uniprot.map(tot), n_no_np=todo.uniprot.map(nonp),
                          n_with_lig=[wl[(u, l)] for u, l in zip(todo.uniprot, todo.lig)])
        old = pd.concat([old, new], ignore_index=True)
        old.to_csv(CACHE, index=False)
        print(f"consultas nuevas: {len(unis)} proteinas, {len(pairs)} pares proteina-ligando")
    return old


def binned(df, col):
    return pd.cut(df[col].clip(lower=1), BINS[col], labels=LABELS[col])


def analyze(s, red, cls, qc):
    res = ROOT / f"results_{s}"
    out = res / "memorization"
    out.mkdir(exist_ok=True)
    red = red[["case_id", "uniprot", "n_total", "n_with_lig", "n_no_np"]]

    # conformacion (como t13: CA del bolsillo, casos con cristales distintos)
    x = pd.read_csv(res / "crystal_rmsd" / "crystal_rmsd.csv")[["case_id", "rmsd_pocket"]].rename(
        columns={"rmsd_pocket": "D"})
    p = pd.read_csv(res / "crystal_rmsd" / "pred_rmsd.csv").merge(x, on="case_id").merge(cls, on="case_id")
    p = p[(p.status_apo == "ok") & (p.status_holo == "ok") & (p.seq_identity_apo >= 0.9)
          & (p.seq_identity_holo >= 0.9) & (p.D >= MIN_XTAL_DIFF)].merge(red, on="case_id")
    a, h, D = p.rmsd_pocket_apo, p.rmsd_pocket_holo, p.D
    p["closer_holo"] = p.delta_pocket_heavy > 0
    p["pos"] = (h ** 2 - a ** 2 + D ** 2) / (2 * D ** 2)

    # aciertos (todas las predicciones con QC, muestra 0)
    r = pd.read_csv(res / "probe_runs.csv")
    st = pd.read_csv(res / "reference_sites.csv")
    good = set(st[st.lig_match.isin(qc["lig_match_ok"])].case_id)
    r = r[(r.status == "ok") & r.case_id.isin(good) & (r.align_rmsd <= qc["max_align_rmsd"])
          & (r.seq_identity >= qc["min_seq_identity"]) & (r.model == 0)].merge(cls, on="case_id").merge(red, on="case_id")
    r["hit"] = r.best_min_dist <= HIT

    conf, hits, corr = [], [], []
    for col in ("n_with_lig", "n_total"):
        p["bin"], r["bin"] = binned(p, col), binned(r, col)
        for pocket in ["all", "cryptic"]:
            pp = p if pocket == "all" else p[p.pocket == pocket]
            for b, g in pp.groupby("bin", observed=False):
                conf.append(dict(count=col, pocket=pocket, bin=b, n_cases=g.case_id.nunique(), n_pred=len(g),
                                 pct_closer_holo=100 * g.closer_holo.mean() if len(g) else np.nan,
                                 median_position=g.pos.median()))
            pc = pp.groupby("case_id").agg(v=(col, "first"), d=("delta_pocket_heavy", "median"), pos=("pos", "median"))
            rho, pv = spearmanr(np.log10(pc.v.clip(lower=1)), pc.d) if len(pc) > 3 else (np.nan, np.nan)
            corr.append(dict(count=col, pocket=pocket, outcome="delta_pocket_heavy (closer to holo)",
                             n_cases=len(pc), spearman=rho, p=pv))
        for conc, g0 in r.groupby("conc"):
            for b, g in g0.groupby("bin", observed=False):
                hits.append(dict(count=col, conc=conc, bin=b, n_cases=g.case_id.nunique(), n_pred=len(g),
                                 pct_hit=100 * g.hit.mean() if len(g) else np.nan))
            rc = g0.groupby("case_id").agg(v=(col, "first"), hit=("hit", "mean"))
            rho, pv = spearmanr(np.log10(rc.v.clip(lower=1)), rc.hit)
            corr.append(dict(count=col, pocket="all", outcome=f"hit rate, {conc} copies", n_cases=len(rc),
                             spearman=rho, p=pv))
    conf, hits, corr = pd.DataFrame(conf), pd.DataFrame(hits), pd.DataFrame(corr)
    conf.to_csv(out / "conformation_by_redundancy.csv", index=False, float_format="%.3f")
    hits.to_csv(out / "hits_by_redundancy.csv", index=False, float_format="%.3f")
    corr.to_csv(out / "correlations.csv", index=False, float_format="%.4f")
    return conf, hits, corr


def main():
    cfg = yaml.safe_load(open(ROOT / "config" / "apo.yaml"))
    cls = pd.read_csv(ROOT / "config" / cfg["pocket_classification"], usecols=["system", "classification"])
    cls = cls.rename(columns={"system": "case_id", "classification": "pocket"})
    idx = pd.concat([pd.read_csv(ROOT / f"results_{s}" / "index.csv") for s in ("apo", "holo")])
    cases = idx.drop_duplicates("case_id")[["case_id", "holo", "apo", "lig_resname"]].rename(columns={"lig_resname": "lig"})
    red = fetch(cases)
    print(red[["n_total", "n_with_lig", "n_no_np"]].describe().round(1).to_string())
    for s in ("apo", "holo"):
        conf, hits, corr = analyze(s, red, cls, cfg["qc"])
        print(f"\n######## {s}")
        print(conf.round(2).to_string(index=False))
        print(hits[hits.conc == 1].round(1).to_string(index=False))
        print(corr.round(3).to_string(index=False))
    print(f"-> results_{{apo,holo}}/memorization/, {CACHE}")


if __name__ == "__main__":
    main()

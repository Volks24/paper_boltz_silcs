"""Parseo de los nombres de corrida de Boltz.

Formato:
  Clu<cluster>_Apo<PDB>_Ch<cadena>_Holo<PDB>_Ch<cadena>_Lig<resname>_<resseq>_<apo|holo>_<tag>_<sonda><conc>

<apo|holo> indica de que estado se tomo la secuencia que se le dio a Boltz.
<tag> es un resto de la plantilla de yaml (siempre 1A9U); se guarda pero no se usa.
<conc> es el numero de copias de sonda (1, 3, 5). En Set_Replicas el nombre dice
siempre 1 aunque haya 3 o 5 copias; ahi la concentracion real sale de la carpeta del
set (boltz_out_set1_x3 -> 3) y se pasa como `conc`.
"""
import re

RUN_RE = re.compile(
    r"^(?P<case_id>Clu(?P<cluster>\d+)"
    r"_Apo(?P<apo>[0-9A-Za-z]{4})_Ch(?P<apo_chain>[0-9A-Za-z]+)"
    r"_Holo(?P<holo>[0-9A-Za-z]{4})_Ch(?P<holo_chain>[0-9A-Za-z]+)"
    r"_Lig(?P<lig_resname>[0-9A-Za-z]+)_(?P<lig_resseq>-?\d+))"
    r"_(?P<seq_state>apo|holo)_(?P<tag>[0-9A-Za-z]+)_(?P<probe>[a-z]+)(?P<conc>\d+)$"
)

ROOT_CONC_RE = re.compile(r"_x(?P<conc>\d+)$")

# Runs N' Poses: RNP_<system_id con '.'->'-'>_holo_<sonda><conc>
RNP_RE = re.compile(r"^(?P<system>RNP_.+)_(?P<seq_state>holo)_(?P<probe>[a-z]+)(?P<conc>\d+)$")


def parse_rnp_name(name, conc=None):
    """Campos de una corrida de Runs N' Poses, o None. Un sistema puede tener varios ligandos:
    el caso (case_id) y la corrida (run) se arman despues, uno por ligando (ver 01_build_index)."""
    m = RNP_RE.match(name)
    if not m:
        return None
    d = m.groupdict()
    d["run_dir"] = name
    d["tag"] = "RNP"
    d["conc_name"] = int(d["conc"])
    d["conc"] = int(conc) if conc is not None else d["conc_name"]
    return d


def conc_from_root(root_name):
    """Copias de sonda segun el nombre de la carpeta del set (..._x3 -> 3), o None."""
    m = ROOT_CONC_RE.search(root_name)
    return int(m["conc"]) if m else None


def parse_run_name(name, conc=None):
    """Devuelve un dict con los campos del nombre, o None si no coincide.

    Si se da `conc`, reemplaza a la del nombre y `run` se rearma con ella para que
    sea unico entre sets (la carpeta original queda en `run_dir`).
    """
    m = RUN_RE.match(name)
    if not m:
        return None
    d = m.groupdict()
    d["run_dir"] = name
    d["cluster"] = int(d["cluster"])
    d["lig_resseq"] = int(d["lig_resseq"])
    d["conc_name"] = int(d["conc"])
    d["conc"] = int(conc) if conc is not None else d["conc_name"]
    d["run"] = f"{d['case_id']}_{d['seq_state']}_{d['tag']}_{d['probe']}{d['conc']}"
    d["apo"] = d["apo"].upper()
    d["holo"] = d["holo"].upper()
    return d

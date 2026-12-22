"""Interacciones de Interactions-search: deduplicacion y tipo desde el punto de vista de la sonda."""
import pandas as pd

# Receptor cargado en un puente salino -> carga opuesta en el ligando.
_REC_NEG = {"ASP", "GLU"}
_REC_POS = {"ARG", "LYS", "HIS", "HIP"}


def dedupe(inter):
    """Una fila por interaccion. Interactions-search da una fila por par de atomos; para
    pi_cation y salt_bridge eso multiplica una misma interaccion (un anillo frente a
    NE/NH1/NH2 de una Arg = 3 filas), asi que se dejan una vez por (residuo, grupo del ligando)."""
    collapse = inter.Type.isin(["pi_cation", "salt_bridge"])
    return pd.concat([inter[~collapse], inter[collapse].drop_duplicates(["case_id", "Type", "Pos R", "Res", "Lig"])])


def probe_type(row):
    """Tipo que una sonda tendria que tener en la posicion del ligando para reproducir la interaccion.

    acceptor (el ligando acepta)      -> hba
    donor (el ligando dona)           -> hbd
    hydrophobic                       -> hydrophobic
    aromatic, pi_cation (anillo lig.) -> aromatic
    salt_bridge con ASP/GLU           -> cation (el ligando aporta la carga +)
    salt_bridge con ARG/LYS/HIS       -> anion
    """
    t = row["Type"]
    if t == "acceptor":
        return "hba"
    if t == "donor":
        return "hbd"
    if t in ("hydrophobic", "aromatic"):
        return t
    if t == "pi_cation":
        return "aromatic" if str(row["Lig"]).startswith("aromatic") else "cation"
    if t == "salt_bridge":
        res = str(row["Res"]).upper()
        return "cation" if res in _REC_NEG else "anion" if res in _REC_POS else None
    return None

"""Grupos funcionales de cada sonda y el tipo de interaccion que representan.

Fuente unica para la tabla del paper y para %TI / %PS. Tomado de
Scripts_Old/probe_confusion.py (PROBE_SITES), que sigue la tabla de referencia del
usuario, con un cambio: el OH del isopropanol (O2) cuenta como donor + aceptor, igual
que en etanol y fenol. Nombres de atomo = CCD; Boltz los conserva en el PDB de salida.

Cada sitio: (atomos, tipos, modo, etiqueta del grupo)
  modo "atom"     -> un sub-sitio por atomo listado
  modo "centroid" -> un unico sub-sitio en el centroide de los atomos
Tipos: hbd (la sonda dona puente H), hba (acepta), hydrophobic, aromatic,
       cation (sonda con carga +), anion (sonda con carga -).
"""

PROBE_SITES = {
    "phenol": [
        (["O1"], ["hbd", "hba"], "atom", "O (hydroxyl)"),
        (["C1", "C2", "C3", "C4", "C5", "C6"], ["aromatic"], "centroid", "Ring (centroid)"),
    ],
    "ethanol": [
        (["O"], ["hbd", "hba"], "atom", "O (hydroxyl)"),
        (["C2"], ["hydrophobic"], "atom", "CH₃"),
    ],
    "acetamide": [
        (["N"], ["hbd"], "atom", "N (amide)"),
        (["O"], ["hba"], "atom", "O (carbonyl)"),
        (["C2"], ["hydrophobic"], "atom", "CH₃"),
    ],
    "isopropanol": [
        (["O2"], ["hbd", "hba"], "atom", "O (hydroxyl)"),
        (["C1", "C3"], ["hydrophobic"], "atom", "2 × CH₃"),
    ],
    "acetonitrile": [
        (["C2"], ["hydrophobic"], "atom", "CH₃"),
    ],
    "methylammonium": [
        (["N1"], ["cation"], "atom", "NH₃⁺"),
    ],
    "acetate": [
        (["O", "OXT"], ["anion"], "centroid", "COO⁻ (centroid)"),
    ],
    "benzene": [
        (["C1", "C2", "C3", "C4", "C5", "C6"], ["aromatic"], "centroid", "Ring (centroid)"),
    ],
}

# Definicion extendida: agrega los grupos que la tabla de referencia no cuenta.
#   acetonitrile   N del nitrilo como aceptor de puente H
#   acetate        cada O del carboxilato como aceptor de puente H y el CH3 como hidrofobico
#   methylammonium NH3+ tambien como donor de puente H
PROBE_SITES_EXTENDED = dict(PROBE_SITES)
PROBE_SITES_EXTENDED.update({
    "acetonitrile": [
        (["C2"], ["hydrophobic"], "atom", "CH₃"),
        (["N"], ["hba"], "atom", "N (nitrile)"),
    ],
    "acetate": [
        (["O", "OXT"], ["anion"], "centroid", "COO⁻ (centroid)"),
        (["O", "OXT"], ["hba"], "atom", "O (carboxylate)"),
        (["CH3"], ["hydrophobic"], "atom", "CH₃"),
    ],
    "methylammonium": [
        (["N1"], ["cation", "hbd"], "atom", "NH₃⁺"),
    ],
})

TYPE_LABELS = {
    "hbd": "H-bond donor",
    "hba": "H-bond acceptor",
    "hydrophobic": "Hydrophobic",
    "aromatic": "Aromatic",
    "cation": "Ionic (positive)",
    "anion": "Ionic (negative)",
}


def type_label(types):
    if set(types) == {"hbd", "hba"}:
        return "H-bond donor + acceptor"
    return " + ".join(TYPE_LABELS[t] for t in types)

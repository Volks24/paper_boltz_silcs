#!/usr/bin/env python3
"""Tabla de grupos funcionales de las 8 sondas y el tipo de interaccion que representan, con la
definicion de referencia y la extendida (src/silc_boltz/probes.py).

Salida: results_paper/summary/t00_probe_groups.png/.csv
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from silc_boltz.probes import PROBE_SITES, PROBE_SITES_EXTENDED, type_label  # noqa: E402
from silc_boltz.tables import draw_table  # noqa: E402

ORDER = ["phenol", "ethanol", "acetamide", "isopropanol", "acetonitrile", "methylammonium", "acetate", "benzene"]
YES, NO = "✓", "–"


def main():
    out = ROOT / "results_paper" / "summary"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for probe in ORDER:
        ref = {(g, tuple(t)) for _, t, _, g in PROBE_SITES[probe]}
        ref_types = {g: set(t) for _, t, _, g in PROBE_SITES[probe]}
        items = [(g, list(t), True) for _, t, _, g in PROBE_SITES[probe]]
        for _, t, _, g in PROBE_SITES_EXTENDED[probe]:
            if (g, tuple(t)) in ref:
                continue
            extra = [x for x in t if x not in ref_types.get(g, set())]   # tipos que agrega la extendida
            items.append((g, extra, False))
        for k, (g, t, in_ref) in enumerate(items):
            rows.append(("" if k else probe.capitalize(), g, type_label(t), YES if in_ref else NO, YES))
    df = pd.DataFrame(rows, columns=["Probe", "Functional group", "Interaction type represented",
                                     "Reference", "Extended"]).set_index("Probe")
    df.to_csv(out / "t00_probe_groups.csv")
    draw_table(df, "Probe functional groups and the interaction types they represent",
               out / "t00_probe_groups.png", bold_last_col=False, first_col_w=1.75,
               col_w=[1.75, 2.3, 1.0, 0.9], text_cols=True, group_rules=True,
               note="Ring and carboxylate (ionic) groups are represented by a single site at their centroid; "
                    "the other groups by the listed atom.\n"
                    "Reference: groups used in the main analysis. Extended: adds the nitrile N and carboxylate O "
                    "as H-bond acceptors,\nthe acetate CH₃ as hydrophobic, and NH₃⁺ as H-bond donor.")
    print(df.to_string())
    print(f"-> {out / 't00_probe_groups.png'}")

    # version simple: solo la definicion de referencia, sin las columnas de definicion
    simple = df[df.Reference == YES][["Functional group", "Interaction type represented"]]
    simple.index = [p if p else "" for p in simple.index]
    simple.index.name = "Probe"
    simple.to_csv(out / "t00_probe_groups_simple.csv")
    draw_table(simple, "Probe functional groups and the interaction types they represent",
               out / "t00_probe_groups_simple.png", bold_last_col=False, first_col_w=1.75, col_w=[1.75, 2.3],
               text_cols=True, group_rules=True,
               note="Ring and carboxylate groups are represented by a single site at their centroid;\n"
                    "the other groups by the listed atom.")
    print(f"-> {out / 't00_probe_groups_simple.png'}")


if __name__ == "__main__":
    main()

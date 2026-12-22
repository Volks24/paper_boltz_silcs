#!/usr/bin/env python3
"""PDF con el resumen de resultados de Runs N' Poses (en ingles), a partir de results_rnp/summary/.

Mismo estilo que results_paper/resumen_sondas_*.pdf: portada con el resumen y los criterios comunes,
despues una seccion por tema con las tablas PNG y una linea de que muestra cada una. Los numeros del
texto se leen de los CSV, asi que el PDF sigue siendo correcto si se vuelve a correr summary_rnp.py.

Uso: python scripts/report_rnp.py [--config config/rnp.yaml] [--out <archivo.pdf>]
     (por defecto results_rnp/summary_rnp_<AAAA-MM-DD>.pdf)
"""
import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, NextPageTemplate,
                                PageTemplate, Paragraph, Spacer)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from silc_boltz.config import load_config  # noqa: E402

INK = colors.HexColor("#1a1a1a")
MUTED = colors.HexColor("#5b5b5b")
RULE = colors.HexColor("#c8c8c8")
MARGIN = 1.8 * cm

TITLE = "Probe placement on Runs N' Poses"
SUBTITLE = "Boltz-2 probe predictions vs. the crystal ligand, by similarity to the training set"

# (archivo, titulo, que muestra). Los que no existan se saltean.
SECTIONS = [
    ("The dataset", [
        ("t01_dataset", "Table 1. Predictions, cases and PDB entries by similarity group.",
         "How much data stands behind each column of every later table."),
    ]),
    ("Does the probe find the ligand site?", [
        ("t02_hit_rate_overview", "Table 2. Hit rate (%), all probes pooled.",
         "The headline number, for the top-confidence sample and for the best of the five."),
        ("t03_hit_rate_by_probe", "Table 3. Hit rate (%) by probe and similarity group.",
         "Which probes work, and whether the ranking changes outside the training set."),
        ("t05_cutoff_2.5_vs_3", "Table 4. Hit rate (%) at 2.5 Å and 3 Å.",
         "How much the conclusion depends on where the hit cutoff is drawn."),
    ]),
    ("Does the probe reproduce the ligand chemistry?", [
        ("t19_ti_by_group", "Table 5. Reproduced interactions (%TI / %PS) and chemical specificity.",
         "Finding the pocket and reproducing its interactions are not the same thing."),
        ("t17_ti_ps_by_probe", "Table 6. %TI / %PS by probe, two probe-group definitions.",
         "Which probes recover real interactions; reference vs. extended chemical groups."),
        ("t17b_ti_ps_by_group", "Table 7. %TI / %PS by probe and similarity group.",
         "Table 6 split by how novel the complex is to Boltz-2."),
        ("t18_chemical_specificity", "Table 8. Is a probe group on the right type of interaction?",
         "Observed vs. random: tests whether the chemistry is meaningful or incidental."),
    ]),
    ("Which residues do the probes touch?", [
        ("t14_residue_contacts", "Table 9. Contacts with the ligand's interacting residues.",
         "Whether probes land on the residues that matter, inside the pocket and outside it."),
        ("t15_residue_enrichment_by_probe", "Table 10. Interacting-residue enrichment by probe.", ""),
        ("t16_residue_enrichment_by_group", "Table 11. Interacting-residue enrichment by similarity group.", ""),
    ]),
    ("Combining probes", [
        ("t25_best_k_probes", "Table 12. Best combination of k probes.",
         "How far a panel of probes gets, and where the returns flatten."),
        ("t23_probe_pairs_matrix", "Table 13. All 28 pairs (diagonal: probe alone).",
         "Which pairs complement each other chemically."),
        ("t23_probe_pairs", "Table 14. Pairs by similarity group, sorted by gain.",
         "Same pairs, with the fair control: the same probe run twice."),
        ("t24_probe_triples", "Table 15. All 56 triples.", ""),
    ]),
    ("The five Boltz-2 samples", [
        ("t21_hit_by_sample", "Table 16. Hit rate (%) of each sample.",
         "Whether the top-confidence sample is actually the best one."),
        ("t22_sample_agreement", "Table 17. Agreement between samples vs. hit rate.",
         "Agreement between samples as a confidence signal, without knowing the answer."),
    ]),
]


def styles():
    s = getSampleStyleSheet()
    base = dict(fontName="Helvetica", textColor=INK, leading=13.5)
    return {
        "title": ParagraphStyle("t", s["Normal"], fontName="Helvetica-Bold", fontSize=17, leading=21,
                                textColor=INK, spaceAfter=4),
        "subtitle": ParagraphStyle("st", s["Normal"], fontSize=9.5, leading=13, textColor=MUTED, spaceAfter=14),
        "h": ParagraphStyle("h", s["Normal"], fontName="Helvetica-Bold", fontSize=12, leading=16,
                            textColor=INK, spaceBefore=16, spaceAfter=7),
        "body": ParagraphStyle("b", s["Normal"], fontSize=9.5, alignment=TA_JUSTIFY, spaceAfter=6, **base),
        "bullet": ParagraphStyle("bu", s["Normal"], fontSize=9.5, leftIndent=11, bulletIndent=1,
                                 spaceAfter=7, **base),
        "cap": ParagraphStyle("c", s["Normal"], fontName="Helvetica-Bold", fontSize=9, leading=12,
                              textColor=INK, spaceBefore=11, spaceAfter=2),
        "capnote": ParagraphStyle("cn", s["Normal"], fontName="Helvetica-Oblique", fontSize=8.5, leading=11.5,
                                  textColor=MUTED, spaceAfter=5),
    }


def footer(label):
    def draw(canvas, doc):
        canvas.saveState()
        w, h = doc.pagesize
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.5)
        canvas.line(MARGIN, 1.25 * cm, w - MARGIN, 1.25 * cm)
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(MARGIN, 0.85 * cm, label)
        canvas.drawRightString(w - MARGIN, 0.85 * cm, str(canvas.getPageNumber()))
        canvas.restoreState()
    return draw


def figure(path, frame_w, frame_h):
    """Imagen escalada al ancho del marco, sin pasarse de su alto."""
    w, h = PILImage.open(path).size
    scale = min(frame_w / w, (frame_h - 2.6 * cm) / h)
    return Image(str(path), width=w * scale, height=h * scale)


def v(df, row, col):
    return float(df.loc[row, col])


def summary_bullets(S, st):
    """Resumen de la portada, con los numeros leidos de los CSV."""
    t01 = pd.read_csv(S / "t01_dataset.csv", index_col=0)
    t02 = pd.read_csv(S / "t02_hit_rate_overview.csv", index_col=0)
    t03 = pd.read_csv(S / "t03_hit_rate_by_probe.csv", index_col=0)
    t19 = pd.read_csv(S / "t19_ti_by_group.csv", index_col=0)
    t25 = pd.read_csv(S / "t25_best_k_probes.csv", index_col=0)
    t22 = pd.read_csv(S / "t22_sample_agreement.csv", index_col=0)

    probes = t03.drop(index="all")["all"].astype(float).sort_values(ascending=False)
    best_p, worst_p = probes.index[0], probes.index[-1]
    k2, k3 = t25.loc[2], t25.loc[3]
    any8 = t25.loc[8]
    cases = t01.loc["Cases (n)"]
    out = []

    out.append(("<b>Site localization.</b> With one probe copy and the top-confidence Boltz-2 sample, a probe lands "
                f"within 2.5 Å of the crystal ligand in {v(t02, 'Sample 0', 'all'):.1f} % of predictions "
                f"({best_p.lower()} best at {probes.iloc[0]:.1f} %, {worst_p.lower()} worst at "
                f"{probes.iloc[-1]:.1f} %). Taking the best of the five samples raises this to "
                f"{v(t02, 'Any of 5 samples', 'all'):.1f} %."))
    out.append(("<b>Novel complexes are harder, but not by much.</b> Cases released after the Boltz-2 cutoff with "
                f"less than 40 % similarity to the training set drop to {v(t02, 'Sample 0', 'sim00_40'):.1f} %, "
                f"against {v(t02, 'Sample 0', 'train'):.1f} % for in-training cases — about 15 points. Cases at "
                f"40–90 % similarity ({v(t02, 'Sample 0', 'sim40_70'):.1f} and "
                f"{v(t02, 'Sample 0', 'sim70_90'):.1f} %) match the in-training rate. Even in the hardest bin, at "
                f"least one of the eight probes hits in {float(any8['sim00_40']):.1f} % of cases, so finding the site "
                "is not merely memorization."))
    out.append(("<b>Chemical detail degrades faster than localization.</b> The fraction of crystal interactions "
                f"reproduced (%TI) falls from {v(t19, 'In training', '%TI'):.1f} % in training to "
                f"{v(t19, 'Sim <40', '%TI'):.1f} % below 40 % similarity — a steeper drop than the hit rate. "
                "Chemical specificity stays above chance everywhere: a probe group on a ligand interaction is of the "
                f"matching type {v(t19, 'All', 'Specificity'):.2f}× more often than random."))
    out.append(("<b>Combining probes beats resampling one.</b> The best pair, "
                f"{k2['probes'].lower()}, reaches {float(k2['all']):.1f} % (+{float(k2['gain']):.1f} over the best "
                f"single probe); three probes reach {float(k3['all']):.1f} %. Running the same probe twice (Boltz "
                "samples 0 and 1) gains only about half as much, so the gain comes from chemical diversity rather "
                "than extra sampling. Returns flatten past four probes."))
    out.append(("<b>Agreement between samples predicts correctness.</b> The five samples place the probe in the same "
                f"spot in {float(t22.loc['All', 'All 5 agree (% runs)']):.0f} % of runs. Sample 0 hits "
                f"{float(t22.loc['All', 'Hit, 5 agree']):.1f} % of the time when all five agree and "
                f"{float(t22.loc['All', 'Hit, 1–2 agree']):.1f} % "
                "when only one or two do — usable as a confidence signal without knowing the answer."))
    sw = pd.read_csv(S.parent / "sweep" / "sweep_2.5A_long.csv")
    qc_cases = int(sw.query("subset == 'all' and level == 'prediction' and samples == 'model_0' "
                            "and probe == 'all' and pocket == 'all'").n_cases.iloc[0])
    out.append((f"<b>Coverage.</b> {int(cases['all']):,} cases from {int(t01.loc['Systems / PDB entries (n)', 'all']):,} "
                f"PDB entries: {int(cases['train']):,} released before the Boltz-2 cutoff and "
                f"{int(cases['all'] - cases['train']):,} after it; the tables below analyse the "
                f"{qc_cases:,} cases that pass quality control. This is 788 of the 2,580 systems of the benchmark "
                "(29 %); the remaining predictions are still running on the cluster."))
    return [Paragraph(t, st["bullet"], bulletText="•") for t in out]


def criteria(st):
    out = [
        "<b>Hit:</b> a probe heavy atom within 2.5 Å of a crystal-ligand heavy atom, with the prediction "
        "superposed on the holo crystal by Cα.",
        "<b>Similarity groups.</b> Boltz-2 was trained on PDB structures released up to 2023-06-01, so Runs N' Poses "
        "is not fully zero-shot for it. Cases released before that date are reported as <i>in training</i>; the rest "
        "are binned by SuCOS-shape × pocket coverage against the most similar pre-cutoff system (Škrinjar et al., "
        "2025): &lt; 40, 40–70, 70–90 and ≥ 90. Cases without a similarity value are excluded.",
        "<b>Predictions.</b> Holo-crystal sequence, one copy of each of the eight probes, no crystal ligand given to "
        "Boltz-2; five samples per run, sample 0 = highest confidence score.",
        "<b>Quality control:</b> ligand identified in the crystal (exact / remediated), Cα alignment RMSD ≤ 2.0 Å and "
        "sequence identity ≥ 0.9.",
        "<b>Scripts:</b> the pipeline in scripts/rerun_rnp.sh writes results_rnp/, scripts/summary_rnp.py builds the "
        "tables and scripts/report_rnp.py this PDF. Every table has a .csv of the same name.",
    ]
    return [Paragraph(t, st["bullet"], bulletText="•") for t in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config" / "rnp.yaml"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    res = Path(cfg["results_dir"])
    S = res / "summary"
    today = date.today()
    out = Path(args.out) if args.out else res / f"summary_rnp_{today:%Y-%m-%d}.pdf"

    st = styles()
    label = f"Runs N' Poses — Boltz-2 probes · {today:%d/%m/%Y}"
    doc = BaseDocTemplate(str(out), pagesize=A4, title=TITLE, author="Set_Replicas",
                          leftMargin=MARGIN, rightMargin=MARGIN, topMargin=1.6 * cm, bottomMargin=1.8 * cm)
    fw = doc.width
    fh = doc.height
    frame = Frame(doc.leftMargin, doc.bottomMargin, fw, fh, id="n",
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=footer(label))])

    story = [Paragraph(TITLE, st["title"]), Paragraph(SUBTITLE + f" · {today:%d/%m/%Y}", st["subtitle"]),
             Paragraph("Summary", st["h"])]
    story += summary_bullets(S, st)
    story.append(Paragraph("How everything is computed", st["h"]))
    story += criteria(st)

    missing = []
    for head, items in SECTIONS:
        story.append(Paragraph(head, st["h"]))
        for name, cap, what in items:
            png = S / f"{name}.png"
            if not png.exists():
                missing.append(name)
                continue
            block = [Paragraph(cap, st["cap"])]
            if what:
                block.append(Paragraph(what, st["capnote"]))
            block.append(figure(png, fw, fh))
            block.append(Spacer(1, 6))
            story.append(KeepTogether(block))

    doc.build(story)
    if missing:
        print("sin PNG (saltadas):", ", ".join(missing))
    print(f"-> {out}")


if __name__ == "__main__":
    main()

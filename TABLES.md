# Tables and figures of the paper, and the code that produces them

Numbering follows the **submitted** manuscript and Supporting Information. Several output
files still carry an earlier SI numbering (for example `figS3_probe_union.png` is Figure S7 of
the submitted SI); the mapping below is authoritative, the file names are not.

All paths under `Set_Paper/` are relative to `Set_Paper/results_paper/`. Figures 2 and S9 and
Figure S1 are assembled by hand and are not written by any script; `Table 1` and `Table S16` are
laid out by hand as well.

## Main text

| # | Title | Script | Output |
|---|---|---|---|
| Table 1 | Cosolvent probes and functional groups | — | laid out by hand |
| Table 2 | Fraction of predictions with a probe on the ligand site | `02_table2_pocket.py` | `table2_hit_rate_by_probe_and_pocket.csv` |
| Table 3 | Crystal-ligand interactions reproduced (%TI, %PS) | `04_table3_ti_ps.py` | `table3_ti_ps_by_pocket.csv` |
| Figure 1 | Detection vs number of probe copies | `03_fig1_copies.py`, `03b_fig1_copies_x7x10.py` | `fig1_copies_curve.png`, `fig1_copies_curve_x7x10.png` |
| Figure 2 | Probe placement in a rigid and a cryptic pocket | `Set_Replicas/scripts/figure_case.py` prepares the superposed coordinates; the panels were rendered by hand in ChimeraX | `fig2_rigid_vs_cryptic.png` (not written by any script) |
| Figure 3 | Cryptic detection by MD and AISM vs threshold | `Set_Replicas/scripts/md_pockets_compare.py` | `Set_Replicas/results_dinamicas/` |
| Figure 4 | Probe placement vs similarity to training | `09_rnp_similarity.py` | `figS_rnp_similarity.png` |

## Supporting Information

| # | Title | Script | Output |
|---|---|---|---|
| Table S1 | Construction of the APO–HOLO prediction set | `01_common_set.py` | printed to stdout |
| Table S2 | Pocket-type distribution at each stage | `02_table2_pocket.py` | `table2_old_vs_new.csv` |
| Table S3 | Composition of the common subset by sequence state | `01_common_set.py` | printed to stdout |
| Table S4 | Occupancy of the ligand site by ligand size | `16_tableS_ligand_size.py` | `tableS_ligand_size.csv` |
| Table S5 | Detection rate for the 28 probe pairs | `07_probe_combos.py` | `tableS_probe_pairs.csv`, `tableS_probe_pairs_matrix.csv` |
| Table S6 | Detection rate for the 56 probe triples | `07_probe_combos.py` | `tableS_probe_triples.csv` |
| Table S7 | Conformational shift of the predicted pocket | `11_conformational.py` | `tableS8_conformational_shift.csv` |
| Table S8 | Absolute deviation of the predicted pocket | `11_conformational.py` | `tableS9_absolute_deviation.csv` |
| Table S9 | Chemical specificity of probe placement | `05_spec_table.py` | `tableS_chemical_specificity.csv` |
| Table S10 | Protein residues contacted by the probe | `06_residue_overlap.py` | `tableS_residue_overlap.csv` |
| Table S11 | Runs N' Poses composition and detection | `20_tableS_rnp_composition.py` | `tableS_rnp_composition.csv` |
| Table S12 | Chemistry of probe placement in Runs N' Poses | `10_rnp_chemistry.py` | `tableS_rnp_chemistry.csv` |
| Table S13 | Confidence metrics, per prediction | `21_tableS_confidence_auc.py` | `tableS_auc_per_prediction.csv` |
| Table S14 | Confidence metrics, per probe copy | `21_tableS_confidence_auc.py` | `tableS_auc_per_copy.csv` |
| Table S15 | Cryptic detection by mixed-solvent MD and AISM | `Set_Replicas/scripts/md_pockets_table_matched.py` | `Set_Replicas/results_dinamicas/table7_matched.csv` |
| Table S16 | Provenance of the 28 input structures | — | curated by hand |
| Figure S1 | Rigid, flexible and cryptic pockets | — | drawn by hand |
| Figure S2 | Distribution of minimum probe–ligand distance | `Set_Replicas/scripts/dist_plot.py` | `Set_Replicas/results_*/` |
| Figure S3 | Sensitivity of detection to the distance cutoff | `13_figS_cutoff_sensitivity.py` | `figS_cutoff_sensitivity.png`, `tableS_cutoff_sensitivity.csv` |
| Figure S4 | Spatial distribution of probe copies | `14_figS_copy_occupancy.py` | `figS_copy_occupancy.png` |
| Figure S5 | Detection by pocket type and sequence state | `03c_figS5_copies_by_group.py` | `figS5_copies_by_group.png` |
| Figure S6 | Pairwise probe complementarity | `17_figS_pair_heatmaps.py` | `figS_pair_heatmaps.png` |
| Figure S7 | Coverage obtained by combining probes | `08_figS3_union.py` | `figS3_probe_union.png` |
| Figure S8 | Matching probe groups to ligand interactions | `05_spec_table.py` (to be confirmed) | `tableS_chemical_specificity.png` |
| Figure S9 | Simultaneous phenol and acetate cofolding | `Set_Replicas/scripts/figure_case.py` prepares the coordinates | rendered by hand in ChimeraX |

## Outputs that are not in the submitted paper

These scripts run and their results are kept for completeness, but no table or figure of the
submitted manuscript uses them:

| Script | Output | Why it is not in the paper |
|---|---|---|
| `15_tableS_all_predictions.py` | `tableS_all_predictions.csv` | detection over all predictions; backs the rates quoted in S3, not a numbered table |
| `18_tableS_spec_copies.py` | `tableS_spec_copies.csv` | backs the 1.41x / 1.28x / 1.25x series quoted in S6 |
| `19_figS_conformational_forest.py` | `figS_conformational_forest.png` | forest plot dropped from the SI |
| `22_tableS_auc_all_cases.py` | `tableS_auc_all_cases.csv` | AUC over all cases; the SI reports the common set only (S13) |
| `23_tableS_strict_cryptic.py` | `tableS_strict_cryptic.csv` | sensitivity analysis of the cryptic definition, not included |

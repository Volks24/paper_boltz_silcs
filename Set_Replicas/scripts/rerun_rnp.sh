#!/bin/bash
# Re-corre el pipeline y los analisis extra para Runs N' Poses (config/rnp.yaml -> results_rnp/).
# Igual que rerun_all.sh salvo lo que requiere apo o la clasificacion de bolsillos (compare_crystals
# y las tablas de results_paper/). Uso: scripts/rerun_rnp.sh   (log por paso en results_rnp/)
set -euo pipefail
PY="${PY:-$HOME/anaconda3/bin/python}"
cd "$(dirname "$0")/.."
C=config/rnp.yaml; R=results_rnp
mkdir -p "$R"

run() {   # run <log> <script> [args...]
  local log="$1"; shift
  echo "=== $(date +%H:%M:%S) $* -> $log"
  "$PY" "$@" > "$log" 2>&1 || { echo "Fallo: $* (ver $log)"; exit 1; }
}

run "$R/01_build_index.log" scripts/01_build_index.py --config "$C"
run "$R/rnp_similarity_classes.log" scripts/rnp_similarity_classes.py --config "$C"
for step in 02_fetch_references 03_measure_probes 04_confidence_plots \
            05_crystal_interactions 06_paper_tables; do
  run "$R/$step.log" "scripts/$step.py" --config "$C"
done
for sites in reference extended; do
  run "$R/07_probe_hotspots_$sites.log" scripts/07_probe_hotspots.py --config "$C" --sites "$sites"
  run "$R/hotspot_specificity_$sites.log" scripts/hotspot_specificity.py --config "$C" --sites "$sites"
done
run "$R/sweep_hits_2.5A.log" scripts/sweep_hits.py --config "$C" --cutoff 2.5
run "$R/sweep_hits_3A.log" scripts/sweep_hits.py --config "$C" --cutoff 3
run "$R/probe_residues.log" scripts/probe_residues.py --config "$C"
run "$R/probe_residues_shell.log" scripts/probe_residues.py --config "$C" --pocket-cutoff 4.5
run "$R/model_variability.log" scripts/model_variability.py --config "$C"
run "$R/summary_rnp.log" scripts/summary_rnp.py --config "$C"   # tablas -> $R/summary/
echo "=== $(date +%H:%M:%S) listo -> $R"

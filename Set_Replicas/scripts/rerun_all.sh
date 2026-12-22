#!/bin/bash
# Re-corre todo (pipeline + analisis extra + tablas del paper) para apo y holo.
# Uso: scripts/rerun_all.sh   (log por paso en results_{apo,holo}/ y results_paper/)
set -euo pipefail
PY="${PY:-$HOME/anaconda3/bin/python}"
cd "$(dirname "$0")/.."

run() {   # run <log> <script> [args...]
  local log="$1"; shift
  echo "=== $(date +%H:%M:%S) $* -> $log"
  "$PY" "$@" > "$log" 2>&1 || { echo "Fallo: $* (ver $log)"; exit 1; }
}

for s in apo holo; do
  C="config/$s.yaml"; R="results_$s"
  mkdir -p "$R"
  for step in 01_build_index 02_fetch_references 03_measure_probes 05_crystal_interactions; do
    run "$R/$step.log" "scripts/$step.py" --config "$C"
  done
  for sites in reference extended; do
    run "$R/07_probe_hotspots_$sites.log" scripts/07_probe_hotspots.py --config "$C" --sites "$sites"
    run "$R/hotspot_specificity_$sites.log" scripts/hotspot_specificity.py --config "$C" --sites "$sites"
  done
  run "$R/sweep_hits_2.5A.log" scripts/sweep_hits.py --config "$C" --cutoff 2.5
  run "$R/sweep_hits_3A.log" scripts/sweep_hits.py --config "$C" --cutoff 3
  run "$R/compare_crystals.log" scripts/compare_crystals.py --config "$C"
  run "$R/probe_residues.log" scripts/probe_residues.py --config "$C"
  run "$R/probe_residues_shell.log" scripts/probe_residues.py --config "$C" --pocket-cutoff 4.5
  run "$R/model_variability.log" scripts/model_variability.py --config "$C"
done

mkdir -p results_paper
run results_paper/pdb_redundancy.log scripts/pdb_redundancy.py
run results_paper/dist_table.log scripts/dist_table.py
run results_paper/dist_plot.log scripts/dist_plot.py
run results_paper/summary_tables.log scripts/summary_tables.py
echo "=== $(date +%H:%M:%S) listo"

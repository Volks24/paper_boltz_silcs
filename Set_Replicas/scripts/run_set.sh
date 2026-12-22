#!/bin/bash
# Corre el pipeline completo (pasos 01-07) para un set.
# Uso: scripts/run_set.sh apo|holo [paso_inicial]   (p. ej. scripts/run_set.sh apo 3)
# El Python tiene que tener biopython, pandas, pyyaml, scipy, matplotlib, tqdm, requests y,
# para el paso 5 (Interactions-search), pydantic, rdkit y openbabel. Se cambia con PY=...
set -euo pipefail

SET="${1:?Uso: $0 apo|holo [paso_inicial]}"
FROM="${2:-1}"
PY="${PY:-$HOME/anaconda3/envs/openfe128/bin/python}"
cd "$(dirname "$0")/.."
CFG="config/${SET}.yaml"
OUT="results_${SET}"
mkdir -p "$OUT"

for step in 01_build_index 02_fetch_references 03_measure_probes 04_confidence_plots \
            05_crystal_interactions 06_paper_tables 07_probe_hotspots; do
  n=$((10#${step%%_*}))
  [ "$n" -lt "$FROM" ] && continue
  echo "=== [$SET] $step ($(date +%H:%M:%S))"
  set +e
  "$PY" "scripts/${step}.py" --config "$CFG" 2>&1 | tee "$OUT/${step}.log" | grep -v "caso/s\]"
  rc=${PIPESTATUS[0]}
  set -e
  [ "$rc" -eq 0 ] || { echo "Fallo $step (ver $OUT/${step}.log)"; exit 1; }
done
echo "=== [$SET] listo -> $OUT"

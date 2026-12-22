#!/bin/bash
# Pipeline completo (pasos 01-07) para los sets Holo y Apo, en el cluster.
#
# Uso (desde Set_Replicas/):
#   sbatch scripts/pipeline.slurm                  # holo y apo, desde el paso 1
#   SETS=apo FROM=3 sbatch scripts/pipeline.slurm  # solo apo, desde el paso 3
#   sbatch --dependency=afterany:<jobid_boltz> scripts/pipeline.slurm   # al terminar Boltz
#
# Las interacciones cristalinas (paso 5) dependen solo del cristal holo: las ya calculadas
# en un set se copian al siguiente antes de correrlo, para no repetir Interactions-search.
#SBATCH -J silc_pipeline
#SBATCH -p cpu
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 2-00:00:00
#SBATCH -o logs/pipeline-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

SETS="${SETS:-holo apo}"
FROM="${FROM:-1}"
export PY="${PY:-$HOME/miniconda3/envs/openfe/bin/python}"
export SILC_WORKERS="${SLURM_CPUS_PER_TASK:-8}"
export MPLBACKEND=Agg

echo "nodo $(hostname)  sets: $SETS  desde paso $FROM  workers $SILC_WORKERS  $(date)"
prev=""
for s in $SETS; do
  if [ -n "$prev" ] && [ -d "results_${prev}/interactions/crystal" ]; then
    mkdir -p "results_${s}/interactions"
    cp -rn "results_${prev}/interactions/crystal" "results_${s}/interactions/"
    echo "cristales copiados de ${prev}: $(ls "results_${s}/interactions/crystal" | wc -l)"
  fi
  scripts/run_set.sh "$s" "$FROM"
  prev="$s"
done
echo "fin $(date)"

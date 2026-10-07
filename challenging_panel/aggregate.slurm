#!/usr/bin/env bash
#SBATCH --job-name=ontAggregate
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
CODE="${ROOT}/git_export/metagenomic_environment_benchmark_release"
OUT="${ROOT}/embedding_results/method_benchmark_data_20260503/analyses/challenging_panel_current_v1"
METHOD="${METHOD:?method name required}"
SEEDS="${SEEDS_PER_CONFIG:-3}"
PY="${ROOT}/conda_envs/method_benchmark_ml_v2/bin/python"
PYTHONPATH="${CODE}/challenging_panel:${PYTHONPATH:-}" "${PY}" "${CODE}/challenging_panel/aggregate_predictions.py" \
  --method "${METHOD}" --panel-metadata "${CODE}/metadata/outer_panel_samples.tsv" \
  --prediction-root "${OUT}/${METHOD}" --expected-configs 6 --seeds-per-config "${SEEDS}" \
  --out-dir "${OUT}/${METHOD}/ensemble"

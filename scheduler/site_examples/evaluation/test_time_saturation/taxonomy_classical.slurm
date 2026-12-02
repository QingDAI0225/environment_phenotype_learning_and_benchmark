#!/usr/bin/env bash
#SBATCH -J testTaxML
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH --array=1-12
#SBATCH -o slurm_logs/taxonomy_classical_%A_%a.out
#SBATCH -e slurm_logs/taxonomy_classical_%A_%a.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${BENCHMARK_WORKSPACE:-${SLURM_SUBMIT_DIR:-$PWD}}}"
export PROJECT_ROOT
PROJECT=${PROJECT_ROOT}
PACKAGE=${RELEASE_PACKAGE:-${BENCHMARK_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}}
OUT="${TEST_TIME_OUT_ROOT:-$PROJECT/embedding_results/method_benchmark_data_20260503/analyses/ont_test_time_depth}"
if (( SLURM_ARRAY_TASK_ID <= 6 )); then
  METHOD=xgb; FOLD=$SLURM_ARRAY_TASK_ID; runtime=xgb_only
else
  METHOD=elastic_net; FOLD=$((SLURM_ARRAY_TASK_ID-6)); runtime=ml
fi
export PYTHONNOUSERSITE=1
ENV_PATH="${ENV_PATH:-$(bash "$PACKAGE/scheduler/site_examples/shared/resolve_method_benchmark_env.sh" "$runtime")}"
"$ENV_PATH/bin/python" \
  "$PACKAGE/evaluation/test_time_saturation/run_taxonomy.py" \
  --method "$METHOD" --fold "$FOLD" --out-root "$OUT"

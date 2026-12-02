#!/usr/bin/env bash
#SBATCH -J testTaxMIL
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH --array=1-6
#SBATCH -o slurm_logs/taxonomy_abmil_%A_%a.out
#SBATCH -e slurm_logs/taxonomy_abmil_%A_%a.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${BENCHMARK_WORKSPACE:-${SLURM_SUBMIT_DIR:-$PWD}}}"
export PROJECT_ROOT
PROJECT=${PROJECT_ROOT}
PACKAGE=${RELEASE_PACKAGE:-${BENCHMARK_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}}
OUT="$PROJECT/embedding_results/method_benchmark_data_20260503/analyses/ont_test_time_depth"
export PYTHONNOUSERSITE=1 TORCH_DISABLE_DYNAMO=1
ENV_PATH="${ENV_PATH:-$(bash "$PACKAGE/scheduler/site_examples/shared/resolve_method_benchmark_env.sh" attention_optuna)}"
"$ENV_PATH/bin/python" \
  "$PACKAGE/evaluation/test_time_saturation/run_taxonomy.py" \
  --method abmil --rank "${RANK:-species}" --fold "$SLURM_ARRAY_TASK_ID" --out-root "$OUT"

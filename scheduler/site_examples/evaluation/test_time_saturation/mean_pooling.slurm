#!/usr/bin/env bash
#SBATCH -J testMeanMIL
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH -t 1-00:00:00
#SBATCH --array=1-6
#SBATCH -o slurm_logs/mean_pooling_%A_%a.out
#SBATCH -e slurm_logs/mean_pooling_%A_%a.err
set -euo pipefail
BENCHMARK_REPO="${BENCHMARK_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
PROJECT_ROOT="${PROJECT_ROOT:-${BENCHMARK_WORKSPACE:-${SLURM_SUBMIT_DIR:-$PWD}}}"
export PROJECT_ROOT
PROJECT=${PROJECT_ROOT}
export PYTHONNOUSERSITE=1 TORCH_DISABLE_DYNAMO=1
export PYTHONPATH="${BENCHMARK_REPO}/evo2_abmil/reference_source/shared"
ENV_PATH="${ENV_PATH:-$(bash "$BENCHMARK_REPO/scheduler/site_examples/shared/resolve_method_benchmark_env.sh" attention_optuna)}"
export LD_LIBRARY_PATH="$ENV_PATH/lib:${LD_LIBRARY_PATH:-}"
"$ENV_PATH/bin/python" \
  "${BENCHMARK_REPO}/evo2_abmil/seed_ensemble/run_saturation.py" \
  --task-manifest "$PROJECT/embedding_results/method_benchmark_data_20260503/analyses/ont_mean_pooling/saturation_tasks.tsv" \
  --task-id "$SLURM_ARRAY_TASK_ID" --device cuda

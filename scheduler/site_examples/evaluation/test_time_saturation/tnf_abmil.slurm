#!/usr/bin/env bash
#SBATCH -J testTNFMIL
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH -t 1-00:00:00
#SBATCH --array=1-6
#SBATCH -o slurm_logs/tnf_abmil_%A_%a.out
#SBATCH -e slurm_logs/tnf_abmil_%A_%a.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${BENCHMARK_WORKSPACE:-${SLURM_SUBMIT_DIR:-$PWD}}}"
export PROJECT_ROOT
PROJECT=${PROJECT_ROOT}
PACKAGE=${RELEASE_PACKAGE:-${BENCHMARK_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}}
export PYTHONNOUSERSITE=1 TORCH_DISABLE_DYNAMO=1
ENV_PATH="${ENV_PATH:-$(bash "$PACKAGE/scheduler/site_examples/shared/resolve_method_benchmark_env.sh" attention_optuna)}"
export LD_LIBRARY_PATH="$ENV_PATH/lib:${LD_LIBRARY_PATH:-}"
"$ENV_PATH/bin/python" \
  "$PACKAGE/evaluation/test_time_saturation/run_tnf.py" \
  --fold "$SLURM_ARRAY_TASK_ID" \
  --out-root "$PROJECT/embedding_results/method_benchmark_data_20260503/analyses/ont_test_time_depth"

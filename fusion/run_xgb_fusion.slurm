#!/usr/bin/env bash
#SBATCH --job-name=finalXGBFusion
#SBATCH --array=1-6%3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/final_xgb_fusion_%A_%a.out
#SBATCH --error=slurm_logs/final_xgb_fusion_%A_%a.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
mkdir -p "$ROOT/slurm_logs"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4
unset PYTHONPATH
args=()
if [[ "${FUSION_REFRESH_FALLBACKS:-0}" == 1 ]]; then args+=(--refresh-outer-fallbacks); fi
exec "$ROOT/conda_envs/method_benchmark_ml_v2/bin/python" \
  "$ROOT/git_export/metagenomic_environment_benchmark_release/fusion/run_xgb_fusion.py" \
  --outer-fold "${SLURM_ARRAY_TASK_ID:?}" --xgb-jobs 4 "${args[@]}"

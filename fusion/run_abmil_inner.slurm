#!/usr/bin/env bash
#SBATCH --job-name=finalABMILBaseInner
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/final_abmil_inner_%A_%a.out
#SBATCH --error=slurm_logs/final_abmil_inner_%A_%a.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
PACKAGE="$ROOT/git_export/metagenomic_environment_benchmark_release"
TASK=$((SLURM_ARRAY_TASK_ID - 1))
OUTER=$((TASK / 5 + 1))
INNER=$((TASK % 5 + 1))
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=6
unset PYTHONPATH
exec "$ROOT/conda_envs/method_benchmark_attention_optuna_v1/bin/python" \
  "$PACKAGE/fusion/run_abmil_inner.py" --outer-fold "$OUTER" --inner-fold "$INNER"

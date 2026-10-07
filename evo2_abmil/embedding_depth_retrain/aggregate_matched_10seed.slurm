#!/usr/bin/env bash
#SBATCH --job-name=evoABMIL10summary
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/matched10_summary_%j.out
#SBATCH --error=slurm_logs/matched10_summary_%j.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONPATH
exec "$ROOT/conda_envs/method_benchmark_ml_20260819_recovered/bin/python" \
  "$ROOT/git_export/metagenomic_environment_benchmark_release/evo2_abmil/embedding_depth_retrain/aggregate_matched_10seed.py"

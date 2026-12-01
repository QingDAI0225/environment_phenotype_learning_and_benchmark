#!/usr/bin/env bash
#SBATCH --job-name=evoABMIL10summary
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/matched10_summary_%j.out
#SBATCH --error=slurm_logs/matched10_summary_%j.err
set -euo pipefail
BENCHMARK_REPO="${BENCHMARK_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONPATH
exec "${PYTHON:-python}" \
  "${BENCHMARK_REPO}/evo2_abmil/embedding_depth_retrain/aggregate_matched_10seed.py"

#!/usr/bin/env bash
#SBATCH -J evoABMILmatchedAudit
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 04:00:00
#SBATCH --output=slurm_logs/aggregate_matched_%j.out
#SBATCH --error=slurm_logs/aggregate_matched_%j.err
set -euo pipefail
BENCHMARK_REPO="${BENCHMARK_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONPATH
exec "$ROOT/conda_envs/method_benchmark_ml_v2/bin/python" \
  "${BENCHMARK_REPO}/evo2_abmil/embedding_depth_retrain/aggregate_matched.py" \
  --method evo2_abmil \
  --out-dir "$ROOT/embedding_results/method_benchmark_data_20260503/analyses/matched_training_ten_model_v1"

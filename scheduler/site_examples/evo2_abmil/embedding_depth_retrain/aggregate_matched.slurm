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
PROJECT_ROOT="${PROJECT_ROOT:-${BENCHMARK_WORKSPACE:-${SLURM_SUBMIT_DIR:-$PWD}}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONPATH
ENV_PATH="${ENV_PATH:-$(bash "$BENCHMARK_REPO/scheduler/site_examples/shared/resolve_method_benchmark_env.sh" ml)}"
exec "$ENV_PATH/bin/python" \
  "${BENCHMARK_REPO}/evaluation/aggregate_matched_depth.py" \
  --method evo2_abmil \
  --out-dir "$ROOT/embedding_results/method_benchmark_data_20260503/analyses/ont_matched_depth"

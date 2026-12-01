#!/usr/bin/env bash
#SBATCH --job-name=taxXGB64MainTable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/xgb64_main_table_%j.out
#SBATCH --error=slurm_logs/xgb64_main_table_%j.err
set -euo pipefail
BENCHMARK_REPO="${BENCHMARK_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT

PROJECT=${PROJECT_ROOT}
BASE="$PROJECT/embedding_results/method_benchmark_data_20260503/analyses"
EXPORT="${BENCHMARK_REPO}"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "$PROJECT/conda_envs/method_benchmark_ml_v2/bin/python" \
  "$EXPORT/taxonomy/aggregate_xgb64_main.py" \
  --result-root "$BASE/taxonomy_training_matched_fullpluspfp_v1/results" \
  --out-dir "$BASE/taxonomy_training_matched_fullpluspfp_v1/performance"

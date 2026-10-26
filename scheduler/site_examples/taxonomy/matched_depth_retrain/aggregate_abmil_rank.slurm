#!/usr/bin/env bash
#SBATCH -J taxABMILsummary
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=12G
#SBATCH -t 02:00:00
#SBATCH -o slurm_logs/aggregate_abmil_rank_%j.out
#SBATCH -e slurm_logs/aggregate_abmil_rank_%j.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
PROJECT=${PROJECT_ROOT}
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "$PROJECT/conda_envs/method_benchmark_ml_20260819_recovered/bin/python" \
  "$PROJECT/git_export/metagenomic_environment_benchmark_release/taxonomy/matched_depth_retrain/aggregate_abmil_rank.py" \
  --rank "${RANK:-genus}" \
  --out-dir "$PROJECT/embedding_results/method_benchmark_data_20260503/analyses/matched_training_ten_model_v1"

#!/usr/bin/env bash
#SBATCH --job-name=finalFusionMainTable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/final_fusion_main_%j.out
#SBATCH --error=slurm_logs/final_fusion_main_%j.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
SCRIPT="$ROOT/git_export/metagenomic_environment_benchmark_release/fusion/aggregate_fusion.py"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONPATH
exec "$ROOT/conda_envs/method_benchmark_ml_v2/bin/python" "$SCRIPT"

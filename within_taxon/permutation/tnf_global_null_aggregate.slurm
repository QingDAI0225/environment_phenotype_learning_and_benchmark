#!/usr/bin/env bash
#SBATCH --job-name=taxonTNFsummary
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --constraint=sapphirerapids
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/summary_%j.out
#SBATCH --error=slurm_logs/summary_%j.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONPATH
exec "$ROOT/conda_envs/method_benchmark_ml_v2/bin/python" \
  "$ROOT/git_export/metagenomic_environment_benchmark_release/within_taxon/permutation/tnf_global_null.py" aggregate

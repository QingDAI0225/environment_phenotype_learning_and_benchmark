#!/usr/bin/env bash
#SBATCH -J withinTaxonC11Warn
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=4G
#SBATCH --constraint=sapphirerapids
#SBATCH -t 00:30:00
#SBATCH --output=slurm_logs/audit_convergence_%j.out
#SBATCH --error=slurm_logs/audit_convergence_%j.err

set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONPATH
"$ROOT/conda_envs/method_benchmark_ml_v2/bin/python" \
  "$ROOT/embedding_results/method_benchmark_data_20260503/analyses/within_kraken_taxon_project_nested_v1/c_grid_decade_11pt_v1/audit_convergence.py"

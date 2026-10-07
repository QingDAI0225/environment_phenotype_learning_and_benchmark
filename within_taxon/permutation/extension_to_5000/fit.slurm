#!/usr/bin/env bash
#SBATCH -J taxonJoint11C5000
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=4G
#SBATCH --constraint=sapphirerapids
#SBATCH -t 02:00:00
#SBATCH --array=1001-5000%120
#SBATCH --output=slurm_logs/fit_%A_%a.out
#SBATCH --error=slurm_logs/fit_%A_%a.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONPATH
exec "$ROOT/conda_envs/method_benchmark_ml_v2/bin/python" \
  "$ROOT/embedding_results/method_benchmark_data_20260503/analyses/within_kraken_taxon_project_nested_v1/c_grid_decade_11pt_v1/joint_project_permutation/extension_to_5000/run_extension.py" fit \
  --permutation "${SLURM_ARRAY_TASK_ID:?}"

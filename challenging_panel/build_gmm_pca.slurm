#!/usr/bin/env bash
#SBATCH --job-name=ontGMMpca
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
CODE="${ROOT}/git_export/metagenomic_environment_benchmark_release"
PY="${ROOT}/conda_envs/method_benchmark_attention_optuna_v1/bin/python"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
PYTHONPATH="${CODE}/challenging_panel:${PYTHONPATH:-}" "${PY}" "${CODE}/challenging_panel/build_gmm_pca.py" "${SLURM_ARRAY_TASK_ID}"

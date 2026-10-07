#!/usr/bin/env bash
#SBATCH --job-name=pacbioABMIL
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/abmil_%A_%a.out
#SBATCH --error=slurm_logs/abmil_%A_%a.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
PACKAGE="$ROOT/git_export/metagenomic_environment_benchmark_release"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
"$ROOT/conda_envs/method_benchmark_attention_optuna_v1/bin/python" "$PACKAGE/pacbio_validation/external_test/infer_evo2_abmil.py" \
  --task-id "${SLURM_ARRAY_TASK_ID:?submit as 1-60 array}"

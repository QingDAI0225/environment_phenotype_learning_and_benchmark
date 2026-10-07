#!/usr/bin/env bash
#SBATCH --job-name=pacbioSatEvo2
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --array=1-60%8
#SBATCH --output=slurm_logs/saturation_evo2_%A_%a.out
#SBATCH --error=slurm_logs/saturation_evo2_%A_%a.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
PACKAGE="$ROOT/git_export/metagenomic_environment_benchmark_release"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$ROOT/conda_envs/method_benchmark_attention_optuna_v1/bin/python" \
  "$PACKAGE/pacbio_validation/external_test/test_time_saturation/evo2_members.py" \
  --task-id "${SLURM_ARRAY_TASK_ID:?}"

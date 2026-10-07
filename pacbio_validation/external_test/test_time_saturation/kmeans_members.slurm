#!/usr/bin/env bash
#SBATCH --job-name=pacbioSatKmeans
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --array=1-72%6
#SBATCH --output=slurm_logs/saturation_kmeans_%A_%a.out
#SBATCH --error=slurm_logs/saturation_kmeans_%A_%a.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
PACKAGE="$ROOT/git_export/metagenomic_environment_benchmark_release"
TASK=${SLURM_ARRAY_TASK_ID:?}
if ((TASK<=18)); then METHOD=kmeans_xgb; MEMBER=$TASK
else METHOD=kmeans_lda; MEMBER=$((TASK-18)); fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$ROOT/conda_envs/method_benchmark_ml_v2/bin/python" \
  "$PACKAGE/pacbio_validation/external_test/test_time_saturation/kmeans_members.py" \
  --method "$METHOD" --task-id "$MEMBER"

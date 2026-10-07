#!/usr/bin/env bash
#SBATCH --job-name=pacbioKmeans
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/embedding_baseline_%A_%a.out
#SBATCH --error=slurm_logs/embedding_baseline_%A_%a.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
PACKAGE="$ROOT/git_export/metagenomic_environment_benchmark_release"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$ROOT/conda_envs/method_benchmark_ml_v2/bin/python" "$PACKAGE/pacbio_validation/external_test/infer_embedding_baseline.py" \
  --method "${METHOD:?kmeans_xgb or kmeans_lda}" --task-id "${SLURM_ARRAY_TASK_ID:?array task required}"

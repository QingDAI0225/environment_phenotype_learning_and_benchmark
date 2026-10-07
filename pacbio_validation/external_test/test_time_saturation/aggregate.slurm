#!/usr/bin/env bash
#SBATCH --job-name=pacbioSatSummary
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/saturation_aggregate_%j.out
#SBATCH --error=slurm_logs/saturation_aggregate_%j.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
PACKAGE="$ROOT/git_export/metagenomic_environment_benchmark_release"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$ROOT/conda_envs/method_benchmark_ml_20260819_recovered/bin/python" \
  "$PACKAGE/pacbio_validation/external_test/test_time_saturation/aggregate.py"

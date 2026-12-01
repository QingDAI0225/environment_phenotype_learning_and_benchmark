#!/usr/bin/env bash
#SBATCH -J testTimeFig
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH -o slurm_logs/aggregate_%j.out
#SBATCH -e slurm_logs/aggregate_%j.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
PROJECT=${PROJECT_ROOT}
PACKAGE=${RELEASE_PACKAGE:-${SLURM_SUBMIT_DIR:-$PWD}}
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg
"${PYTHON:-python}" \
  "$PACKAGE/evaluation/test_time_saturation/aggregate.py"

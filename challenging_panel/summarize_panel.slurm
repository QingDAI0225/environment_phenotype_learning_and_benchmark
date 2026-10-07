#!/usr/bin/env bash
#SBATCH --job-name=ontFinalFigure
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=02:00:00
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
CODE="${ROOT}/git_export/metagenomic_environment_benchmark_release"
PY="${ROOT}/conda_envs/method_benchmark_ml_20260819_recovered/bin/python"
PYTHONPATH="${CODE}/challenging_panel:${PYTHONPATH:-}" "${PY}" "${CODE}/challenging_panel/summarize_panel.py"

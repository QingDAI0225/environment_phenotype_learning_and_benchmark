#!/usr/bin/env bash
#SBATCH --job-name=ontRankABMIL
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
CODE="${ROOT}/git_export/metagenomic_environment_benchmark_release"
OUT="${ROOT}/embedding_results/method_benchmark_data_20260503/analyses/challenging_panel_current_v1"
PYTHONPATH="${CODE}/challenging_panel:${PYTHONPATH:-}" python "${CODE}/challenging_panel/convert_abmil_rank_reports.py" \
  --source-reports "${OUT}/taxonomy/reports" \
  --panel-metadata "${CODE}/metadata/outer_panel_samples.tsv" \
  --out-dir "${OUT}/abmil_reports"

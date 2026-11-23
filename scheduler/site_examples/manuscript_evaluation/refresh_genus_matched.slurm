#!/usr/bin/env bash
#SBATCH -J genusABMILreport
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 02:00:00
#SBATCH -o slurm_logs/refresh_genus_matched_%j.out
#SBATCH -e slurm_logs/refresh_genus_matched_%j.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
PROJECT=${PROJECT_ROOT}
cd "$PROJECT"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHON="$PROJECT/conda_envs/method_benchmark_ml_20260819_recovered/bin/python"
EVALUATION="$PROJECT/git_export/metagenomic_environment_benchmark_release/manuscript_evaluation"
"$PYTHON" "$EVALUATION/build_manuscript_results.py"
"$PYTHON" "$EVALUATION/summarize_core_oof_confusion.py"
"$PYTHON" "$EVALUATION/plot_core_oof_confusion.py"
"$PYTHON" "$EVALUATION/export_overleaf_core_table.py"
"$PYTHON" "$EVALUATION/collect_manuscript_outputs.py"

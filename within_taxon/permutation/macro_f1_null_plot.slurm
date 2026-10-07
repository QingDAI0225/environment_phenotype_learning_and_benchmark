#!/usr/bin/env bash
#SBATCH --job-name=taxonF1plot
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=slurm_logs/plot_%j.out
#SBATCH --error=slurm_logs/plot_%j.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONPATH
"$ROOT/conda_envs/method_benchmark_ml_20260819_recovered/bin/python" \
  "$ROOT/git_export/metagenomic_environment_benchmark_release/manuscript_evaluation/plot_within_taxon_metric_comparison.py"
"$ROOT/conda_envs/method_benchmark_ml_20260819_recovered/bin/python" \
  "$ROOT/git_export/metagenomic_environment_benchmark_release/manuscript_evaluation/collect_manuscript_outputs.py"

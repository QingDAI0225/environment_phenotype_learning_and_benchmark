#!/usr/bin/env bash
#SBATCH --job-name=finalABMILFusionSelect
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/final_abmil_select_%A_%a.out
#SBATCH --error=slurm_logs/final_abmil_select_%A_%a.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
PACKAGE="$ROOT/git_export/metagenomic_environment_benchmark_release"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4
unset PYTHONPATH
exec "$ROOT/conda_envs/taxonomy_embedding_attention_mil/bin/python" \
  "$PACKAGE/fusion/select_abmil_fusion.py" --outer-fold "${SLURM_ARRAY_TASK_ID:?}"

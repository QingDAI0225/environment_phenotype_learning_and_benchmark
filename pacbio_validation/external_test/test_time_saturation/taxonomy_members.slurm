#!/usr/bin/env bash
#SBATCH --job-name=pacbioSatTax
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --array=1-54%12
#SBATCH --output=slurm_logs/saturation_taxonomy_%A_%a.out
#SBATCH --error=slurm_logs/saturation_taxonomy_%A_%a.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
PACKAGE="$ROOT/git_export/metagenomic_environment_benchmark_release"
TASK=${SLURM_ARRAY_TASK_ID:?}
if [[ -n ${METHOD_OVERRIDE:-} ]]; then METHOD=$METHOD_OVERRIDE; MEMBER=$TASK; PYTHON="$ROOT/conda_envs/method_benchmark_attention_optuna_v1/bin/python"
elif ((TASK<=18)); then METHOD=xgb_family; MEMBER=$TASK; PYTHON="$ROOT/conda_envs/method_benchmark_ml_v2/bin/python"
elif ((TASK<=36)); then METHOD=enet_species; MEMBER=$((TASK-18)); PYTHON="$ROOT/conda_envs/method_benchmark_ml_v2/bin/python"
else METHOD=taxonomy_abmil_species; MEMBER=$((TASK-36)); PYTHON="$ROOT/conda_envs/method_benchmark_attention_optuna_v1/bin/python"; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PYTHON" "$PACKAGE/pacbio_validation/external_test/test_time_saturation/taxonomy_members.py" \
  --method "$METHOD" --task-id "$MEMBER"

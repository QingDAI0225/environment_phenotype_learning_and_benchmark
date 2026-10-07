#!/usr/bin/env bash
#SBATCH -J testTaxML
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH --array=1-12
#SBATCH -o slurm_logs/taxonomy_classical_%A_%a.out
#SBATCH -e slurm_logs/taxonomy_classical_%A_%a.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
PROJECT=${PROJECT_ROOT}
OUT="${TEST_TIME_OUT_ROOT:-$PROJECT/embedding_results/method_benchmark_data_20260503/analyses/final_test_time_saturation_v1}"
if (( SLURM_ARRAY_TASK_ID <= 6 )); then METHOD=xgb; FOLD=$SLURM_ARRAY_TASK_ID;
else METHOD=elastic_net; FOLD=$((SLURM_ARRAY_TASK_ID-6)); fi
export PYTHONNOUSERSITE=1
"$PROJECT/conda_envs/method_benchmark_ml_v2/bin/python" \
  "$PROJECT/git_export/metagenomic_environment_benchmark_release/manuscript_evaluation/test_time_saturation/run_taxonomy.py" \
  --method "$METHOD" --fold "$FOLD" --out-root "$OUT"

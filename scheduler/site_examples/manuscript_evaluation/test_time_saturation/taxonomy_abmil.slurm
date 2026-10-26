#!/usr/bin/env bash
#SBATCH -J testTaxMIL
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH --array=1-6
#SBATCH -o slurm_logs/taxonomy_abmil_%A_%a.out
#SBATCH -e slurm_logs/taxonomy_abmil_%A_%a.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
PROJECT=${PROJECT_ROOT}
OUT="$PROJECT/embedding_results/method_benchmark_data_20260503/analyses/final_test_time_saturation_v1"
export PYTHONNOUSERSITE=1 TORCH_DISABLE_DYNAMO=1
"$PROJECT/conda_envs/method_benchmark_attention_optuna_v1/bin/python" \
  "$PROJECT/git_export/metagenomic_environment_benchmark_release/manuscript_evaluation/test_time_saturation/run_taxonomy.py" \
  --method abmil --rank "${RANK:-species}" --fold "$SLURM_ARRAY_TASK_ID" --out-root "$OUT"

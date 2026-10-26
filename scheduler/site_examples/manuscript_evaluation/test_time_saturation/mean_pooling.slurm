#!/usr/bin/env bash
#SBATCH -J testMeanMIL
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH -t 1-00:00:00
#SBATCH --array=1-6
#SBATCH -o slurm_logs/mean_pooling_%A_%a.out
#SBATCH -e slurm_logs/mean_pooling_%A_%a.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
PROJECT=${PROJECT_ROOT}
export PYTHONNOUSERSITE=1 TORCH_DISABLE_DYNAMO=1
export PYTHONPATH="$PROJECT/git_export/metagenomic_environment_benchmark_release/evo2_abmil/reference_source/shared"
export LD_LIBRARY_PATH="$PROJECT/conda_envs/method_benchmark_attention_optuna_v1/lib:${LD_LIBRARY_PATH:-}"
"$PROJECT/conda_envs/method_benchmark_attention_optuna_v1/bin/python" \
  "$PROJECT/git_export/metagenomic_environment_benchmark_release/evo2_abmil/seed_ensemble/run_saturation.py" \
  --task-manifest "$PROJECT/embedding_results/method_benchmark_data_20260503/analyses/final_test_time_saturation_v1/mean_pooling_tasks.tsv" \
  --task-id "$SLURM_ARRAY_TASK_ID" --device cuda

#!/usr/bin/env bash
#SBATCH -J testAnch
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 08:00:00
#SBATCH --array=1-18
#SBATCH -o slurm_logs/anchor_%A_%a.out
#SBATCH -e slurm_logs/anchor_%A_%a.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
PROJECT=${PROJECT_ROOT}
DATA="$PROJECT/embedding_results/method_benchmark_data_20260503"
FOLD=$(( (SLURM_ARRAY_TASK_ID-1)/3+1 ))
SEEDS=(20260819 20260820 20260821)
SEED=${SEEDS[$(( (SLURM_ARRAY_TASK_ID-1)%3 ))]}
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
"$PROJECT/conda_envs/method_benchmark_ml_v2/bin/python" \
  "$PROJECT/git_export/metagenomic_environment_benchmark_release/manuscript_evaluation/test_time_saturation/run_anchor.py" \
  --model-root "$DATA/analyses/gmm_anchor_deterministic_v1/results/unsupervised" \
  --pca-cache-root "$DATA/analyses/gmm_anchor_deterministic_v1/assets/pca_cache" \
  --subset-dir "$DATA/analyses/final_test_time_saturation_v1/anchor_subsets" \
  --out-dir "$DATA/analyses/final_test_time_saturation_v1/gmm_anchor_units" \
  --outer-fold "$FOLD" --seed "$SEED"

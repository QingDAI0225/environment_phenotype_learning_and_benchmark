#!/usr/bin/env bash
#SBATCH -J gmmTest
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 08:00:00
#SBATCH --array=1-18
#SBATCH -o slurm_logs/gmm_%A_%a.out
#SBATCH -e slurm_logs/gmm_%A_%a.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${BENCHMARK_WORKSPACE:-${SLURM_SUBMIT_DIR:-$PWD}}}"
export PROJECT_ROOT
PROJECT=${PROJECT_ROOT}
PACKAGE=${RELEASE_PACKAGE:-${BENCHMARK_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}}
DATA="$PROJECT/embedding_results/method_benchmark_data_20260503"
FOLD=$(( (SLURM_ARRAY_TASK_ID-1)/3+1 ))
SEEDS=(20260819 20260820 20260821)
SEED=${SEEDS[$(( (SLURM_ARRAY_TASK_ID-1)%3 ))]}
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
ENV_PATH="${ENV_PATH:-$(bash "$PACKAGE/scheduler/site_examples/shared/resolve_method_benchmark_env.sh" ml)}"
"$ENV_PATH/bin/python" \
  "$PACKAGE/evaluation/test_time_saturation/run_gmm.py" \
  --model-root "$DATA/analyses/ont_gmm_full_depth/results/unsupervised" \
  --pca-cache-root "$DATA/analyses/ont_gmm_full_depth/assets/pca_cache" \
  --subset-dir "$DATA/analyses/ont_test_time_depth/gmm_subsets" \
  --out-dir "$DATA/analyses/ont_test_time_depth/gmm_soft_assignment_units" \
  --outer-fold "$FOLD" --seed "$SEED"

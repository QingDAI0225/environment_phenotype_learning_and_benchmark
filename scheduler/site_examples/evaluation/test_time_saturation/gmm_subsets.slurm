#!/usr/bin/env bash
#SBATCH -J gmmTestIdx
#SBATCH -c 2
#SBATCH --mem=12G
#SBATCH -t 04:00:00
#SBATCH -o slurm_logs/gmm_subsets_%j.out
#SBATCH -e slurm_logs/gmm_subsets_%j.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
PROJECT=${PROJECT_ROOT}
PACKAGE=${RELEASE_PACKAGE:-${SLURM_SUBMIT_DIR:-$PWD}}
DATA="$PROJECT/embedding_results/method_benchmark_data_20260503"
"$PROJECT/conda_envs/method_benchmark_ml_v2/bin/python" \
  "$PACKAGE/evaluation/test_time_saturation/prepare_gmm_subsets.py" \
  --packed-samples "$DATA/analyses/ont_gmm_full_depth/assets/packed/samples.tsv" \
  --run-index "${RUN_INDEX:-$PROJECT/core_run_index.tsv}" \
  --manifest "$DATA/analyses/ont_read_subsets/subsets_nine.tsv" \
  --out-dir "$DATA/analyses/ont_test_time_depth/gmm_subsets"

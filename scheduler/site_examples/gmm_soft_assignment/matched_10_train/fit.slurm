#!/usr/bin/env bash
#SBATCH -J gmm10x10
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=48G
#SBATCH -t 1-00:00:00
#SBATCH -o slurm_logs/fit_%A_%a.out
#SBATCH -e slurm_logs/fit_%A_%a.err
set -euo pipefail
BENCHMARK_REPO="${BENCHMARK_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
PROJECT_ROOT="${PROJECT_ROOT:-${BENCHMARK_WORKSPACE:-${SLURM_SUBMIT_DIR:-$PWD}}}"
export PROJECT_ROOT
: "${DEPTH_SET:?}" "${SLURM_ARRAY_TASK_ID:?}"
PROJECT=${PROJECT_ROOT}
BASE=$PROJECT/embedding_results/method_benchmark_data_20260503
ROOT=$BASE/analyses/ont_gmm_matched_depth
GMM=$BASE/analyses/ont_gmm_full_depth
FROZEN=$BASE/analyses/ont_read_subsets
source "$BENCHMARK_REPO/scheduler/site_examples/shared/matched_depth_task.sh"
if [[ $DEPTH_SET == 2000 ]]; then SUBSET=$FROZEN/subsets_2000.tsv; else SUBSET=$FROZEN/subsets_nine.tsv; fi
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONPATH
exec "${GMM_PYTHON:-python}" \
  "${BENCHMARK_REPO}/gmm_soft_assignment/depth_models/run_matched.py" \
  --depth "$DEPTH" --outer-fold "$FOLD" --train-replicate "$TRAIN_REP" \
  --packed-dir "$GMM/assets/packed" \
  --run-index "${RUN_INDEX:-$PROJECT/core_run_index.tsv}" \
  --subset-manifest "$SUBSET" \
  --out-dir "$ROOT/results"

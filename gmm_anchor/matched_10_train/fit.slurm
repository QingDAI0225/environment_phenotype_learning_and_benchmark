#!/usr/bin/env bash
#SBATCH -J gmmAnchor10x10
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=48G
#SBATCH -t 1-00:00:00
#SBATCH -o slurm_logs/fit_%A_%a.out
#SBATCH -e slurm_logs/fit_%A_%a.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
: "${DEPTH_SET:?}" "${SLURM_ARRAY_TASK_ID:?}"
PROJECT=${PROJECT_ROOT}
BASE=$PROJECT/embedding_results/method_benchmark_data_20260503
ROOT=$BASE/analyses/gmm_anchor_training_ten_model_v3
GMM=$BASE/analyses/gmm_anchor_deterministic_v1
FROZEN=$BASE/analyses/abmil_reconstructed_index_parity_v1/frozen_inputs
TASK=$((SLURM_ARRAY_TASK_ID-1))
TRAIN_REP=$((TASK%10+1))
FOLD=$((TASK/10%6+1))
if [[ $DEPTH_SET == 2000 ]]; then DEPTH=2000; SUBSET=$FROZEN/subsets_2000.tsv
elif [[ $DEPTH_SET == low9 ]]; then
  DEPTHS=(5 10 20 50 100 300 500 1000 1500)
  DEPTH=${DEPTHS[$((TASK/60))]}; SUBSET=$FROZEN/subsets_nine.tsv
else exit 2; fi
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONPATH
exec "$PROJECT/conda_envs/method_benchmark_torch_cuda_v2_reconstructed_v1/bin/python" \
  "$PROJECT/git_export/metagenomic_environment_benchmark_release/gmm_anchor/gmm_anchor_reproduction/run.py" \
  --depth "$DEPTH" --outer-fold "$FOLD" --train-replicate "$TRAIN_REP" \
  --packed-dir "$GMM/assets/packed" \
  --run-index "$BASE/formal_backup_embeddings_20260705/metadata/core_run_index_subset.tsv" \
  --subset-manifest "$SUBSET" --reference-root "$GMM/results" \
  --pca-cache-dir "$GMM/assets/pca_cache" --out-dir "$ROOT/results"

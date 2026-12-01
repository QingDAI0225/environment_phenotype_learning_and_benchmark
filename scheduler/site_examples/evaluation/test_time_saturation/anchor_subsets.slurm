#!/usr/bin/env bash
#SBATCH -J testAnchIdx
#SBATCH -c 2
#SBATCH --mem=12G
#SBATCH -t 04:00:00
#SBATCH -o slurm_logs/anchor_subsets_%j.out
#SBATCH -e slurm_logs/anchor_subsets_%j.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
PROJECT=${PROJECT_ROOT}
PACKAGE=${RELEASE_PACKAGE:-${SLURM_SUBMIT_DIR:-$PWD}}
DATA="$PROJECT/embedding_results/method_benchmark_data_20260503"
"$PROJECT/conda_envs/method_benchmark_ml_v2/bin/python" \
  "$PACKAGE/evaluation/test_time_saturation/prepare_anchor_subsets.py" \
  --packed-samples "$DATA/feature_cache/anchor_allocation_shift0_l20_4kb_l2_seed20260819_schema2/samples.tsv" \
  --run-index "$DATA/formal_backup_embeddings_20260705/metadata/core_run_index_subset.tsv" \
  --manifest "$DATA/analyses/ont_read_subsets/subsets_nine.tsv" \
  --out-dir "$DATA/analyses/final_test_time_saturation_v1/anchor_subsets"

#!/usr/bin/env bash
#SBATCH -J ontLenEvo2
#SBATCH -A graneklab_h200
#SBATCH -p h200-hp
#SBATCH --qos=graneklab_h200
#SBATCH --gres=gpu:h200:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH --array=1-450%8
#SBATCH -o /work/qd33/DNA_language_model/embedding_results/method_benchmark_data_20260503/analyses/ont_core_read_length_ablation_v1/logs/%x_%A_%a.out
#SBATCH -e /work/qd33/DNA_language_model/embedding_results/method_benchmark_data_20260503/analyses/ont_core_read_length_ablation_v1/logs/%x_%A_%a.err

set -euo pipefail
ROOT=/work/qd33/DNA_language_model
SCRIPT="$ROOT/git_export/method_benchmark_reproduction_20261005/read_length_ablation/embed_mean.py"
SIF="$ROOT/pacbio_validation/external_test/container/evo2_7b_light.sif"
HF_HOME="$ROOT/evo2_embedding_cache/hf_cache"
TRITON_CACHE_DIR="$ROOT/evo2_embedding_cache/triton_cache"
mkdir -p "$HF_HOME" "$TRITON_CACHE_DIR"
apptainer exec --nv --bind "$ROOT" --env HF_HOME="$HF_HOME" --env TRITON_CACHE_DIR="$TRITON_CACHE_DIR" \
  "$SIF" python3 "$SCRIPT" --task-id "${SLURM_ARRAY_TASK_ID:?}" --keep-reads

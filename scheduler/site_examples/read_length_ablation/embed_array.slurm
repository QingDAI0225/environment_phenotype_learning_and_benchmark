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
#SBATCH -o %x_%A_%a.out
#SBATCH -e %x_%A_%a.err

set -euo pipefail
BENCHMARK_REPO="${BENCHMARK_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
ROOT="${BENCHMARK_WORKSPACE:?Set BENCHMARK_WORKSPACE to your data directory}"
SCRIPT="${BENCHMARK_REPO}/read_length_ablation/embed_mean.py"
SIF="${EVO2_CONTAINER:?Set EVO2_CONTAINER to the Evo2 image}"
HF_HOME="$ROOT/evo2_embedding_cache/hf_cache"
TRITON_CACHE_DIR="$ROOT/evo2_embedding_cache/triton_cache"
mkdir -p "$HF_HOME" "$TRITON_CACHE_DIR"
apptainer exec --nv --bind "$ROOT,$BENCHMARK_REPO" --env HF_HOME="$HF_HOME" --env TRITON_CACHE_DIR="$TRITON_CACHE_DIR" \
  "$SIF" python3 "$SCRIPT" --task-id "${SLURM_ARRAY_TASK_ID:?}" --keep-reads

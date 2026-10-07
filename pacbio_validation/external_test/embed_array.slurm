#!/usr/bin/env bash
#SBATCH --job-name=pacbioEvo2
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=180G
#SBATCH --time=24:00:00
#SBATCH --signal=B:TERM@180
#SBATCH --output=slurm_logs/evo2_%A_%a.out
#SBATCH --error=slurm_logs/evo2_%A_%a.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
OUT="$ROOT/pacbio_validation/external_test"
SIF="$OUT/container/evo2_7b_light.sif"
[[ -s "$SIF" && -s "$OUT/container/evo2_7b_light.sif.sha256" ]]
( cd "$OUT/container" && sha256sum -c evo2_7b_light.sif.sha256 --quiet )
export GROUP_INDEX="$OUT/embedding/group_index.tsv"
export EMBEDDING_ROOT="$OUT/embedding"
export EVO2_CONTAINER="$SIF"
export EVO2_CACHE_ROOT="$OUT/evo2_cache"
export ANALYSIS_TAG=frag4000_pacbio2000
export BATCH_SIZE=32
export GPU_LABEL=pacbio_h200_evo2_7b_blocks20_mlp_l3
export TASK_ID="${SLURM_ARRAY_TASK_ID:?submit as grouped array}"
bash "$ROOT/git_export/metagenomic_environment_benchmark_release/embedding/run_embedding_array.sh"

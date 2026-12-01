#!/usr/bin/env bash
#SBATCH -J evo2Pack
#SBATCH --gres=gpu:h200:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 24:00:00
#SBATCH --signal=B:TERM@180
#SBATCH -o logs/%x_%A_%a.out
#SBATCH -e logs/%x_%A_%a.err

set -euo pipefail

BENCHMARK_REPO="${BENCHMARK_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "${BENCHMARK_REPO}/scheduler/site_examples/shared/path_config.sh"

GROUP_INDEX="${GROUP_INDEX:?GROUP_INDEX must point to group_index.tsv from build_embedding_groups.py}"
EMBEDDING_ROOT="${EMBEDDING_ROOT:?EMBEDDING_ROOT must be the embedding analysis output root}"
EVO2_CONTAINER="${EVO2_CONTAINER:?EVO2_CONTAINER must point to the Evo2 apptainer/singularity image}"
EVO2_CACHE_ROOT="${EVO2_CACHE_ROOT:-${DNA_LM_ROOT}/evo2_embedding_cache}"
MODEL="${MODEL:-evo2_7b}"
LAYER="${LAYER:-blocks.20.mlp.l3}"
LAYER_LABEL="${LAYER_LABEL:-blocks20_mlp_l3}"
BATCH_SIZE="${BATCH_SIZE:-32}"
ANALYSIS_TAG="${ANALYSIS_TAG:-frag4000_evo2_l20}"
GPU_LABEL="${GPU_LABEL:-evo2_${LAYER_LABEL}_${ANALYSIS_TAG}_batch${BATCH_SIZE}}"
INPUT_DIR="${INPUT_DIR:-${EMBEDDING_ROOT}/input_fragments}"
OUT_ROOT="${OUT_ROOT:-${EMBEDDING_ROOT}/${LAYER_LABEL}/${ANALYSIS_TAG}/output_batch${BATCH_SIZE}}"
STATUS_ROOT="${STATUS_ROOT:-${EMBEDDING_ROOT}/${LAYER_LABEL}/${ANALYSIS_TAG}/status_batch${BATCH_SIZE}}"

TASK_ID="${SLURM_ARRAY_TASK_ID:-${TASK_ID:?TASK_ID or SLURM_ARRAY_TASK_ID must be set}}"
GROUP_MANIFEST="$(
  awk -F '\t' -v n="${TASK_ID}" 'NR == n + 1 {print $2}' "${GROUP_INDEX}" | tr -d '\r'
)"
if [[ -z "${GROUP_MANIFEST}" || ! -f "${GROUP_MANIFEST}" ]]; then
  echo "[ERROR] no group manifest for task ${TASK_ID}: ${GROUP_MANIFEST}" >&2
  exit 2
fi

HF_HOME="${HF_HOME:-${EVO2_CACHE_ROOT}/hf_cache}"
TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${EVO2_CACHE_ROOT}/triton_cache}"
mkdir -p "${OUT_ROOT}" "${STATUS_ROOT}" "${HF_HOME}" "${TRITON_CACHE_DIR}"

echo "[INFO] host=$(hostname) date=$(date -Is) task=${TASK_ID}"
echo "[INFO] group_manifest=${GROUP_MANIFEST}"
echo "[INFO] out_root=${OUT_ROOT}"
nvidia-smi || true

apptainer exec --nv \
  --bind "${BENCHMARK_REPO},${DNA_LM_ROOT},${EVO2_CACHE_ROOT}" \
  --env HF_HOME="${HF_HOME}" \
  --env TRITON_CACHE_DIR="${TRITON_CACHE_DIR}" \
  "${EVO2_CONTAINER}" \
  python3 "${BENCHMARK_REPO}/embedding/embed_group.py" \
    --selected-runs "${GROUP_MANIFEST}" \
    --input-dir "${INPUT_DIR}" \
    --out-root "${OUT_ROOT}" \
    --status-root "${STATUS_ROOT}" \
    --model "${MODEL}" \
    --layer "${LAYER}" \
    --batch-size "${BATCH_SIZE}" \
    --gpu-label "${GPU_LABEL}" \
    --resume-mode skip-complete \
    --incomplete-action delete \
    --write-packed-sample-matrix

#!/usr/bin/env bash
#SBATCH -J evoDepthAB
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH -t 2-00:00:00

set -euo pipefail
BENCHMARK_REPO="${BENCHMARK_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
ROOT="${BENCHMARK_REPO}/evo2_abmil"
ENV_PATH="${ENV_PATH:?Need ENV_PATH}"
OUT_DIR="${OUT_DIR:?Need OUT_DIR}"
ASSET_MANIFEST="${ASSET_MANIFEST:?Set ASSET_MANIFEST to the ONT read embedding index}"
SUBSET_MANIFEST="${SUBSET_MANIFEST:?Need SUBSET_MANIFEST}"
TASK_ID="${SLURM_ARRAY_TASK_ID:?Need SLURM_ARRAY_TASK_ID}"
IFS=, read -r -a DEPTHS <<< "${DEPTH_LIST:-2000}"
[[ ${#DEPTHS[@]} -gt 0 ]] || { printf '[ERROR] empty DEPTH_LIST\n' >&2; exit 1; }
(( TASK_ID >= 1 && TASK_ID <= ${#DEPTHS[@]} * 6 )) || {
  printf '[ERROR] array task %s exceeds configured depths\n' "${TASK_ID}" >&2
  exit 1
}
DEPTH="${DEPTHS[$(((TASK_ID - 1) / 6))]}"
FOLD="$((((TASK_ID - 1) % 6) + 1))"
export LD_LIBRARY_PATH="${ENV_PATH}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONNOUSERSITE=1
export TORCH_DISABLE_DYNAMO=1
export PYTHONPATH="${ROOT}/shared:${ROOT}/attention_mil:${ROOT}/environment_attention_optuna"
alignment_args=()
if [[ ${ALIGN_MAIN:-1} == 1 ]]; then
  alignment_args=(--align-main)
fi
"${ENV_PATH}/bin/python" "${ROOT}/embedding_depth_retrain/run.py" \
  "${alignment_args[@]}" \
  --sample-order "${SAMPLE_ORDER:-project}" --asset-manifest "${ASSET_MANIFEST}" --run-index "${RUN_INDEX:-$BENCHMARK_REPO/metadata/core_run_index_subset.tsv}" --subset-manifest "${SUBSET_MANIFEST}" \
  --out-dir "${OUT_DIR}" --outer-fold "${FOLD}" --depth "${DEPTH}" --device cuda

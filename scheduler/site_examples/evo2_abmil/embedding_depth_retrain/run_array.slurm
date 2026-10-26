#!/usr/bin/env bash
#SBATCH -J evoDepthAB
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH -t 2-00:00:00

set -euo pipefail
ROOT="${METHOD_BENCHMARK_EXPORT_ROOT:?Need METHOD_BENCHMARK_EXPORT_ROOT}"
ENV_PATH="${ENV_PATH:?Need ENV_PATH}"
OUT_DIR="${OUT_DIR:?Need OUT_DIR}"
SOURCE_ROOT="${SOURCE_ROOT:?Need SOURCE_ROOT}"
SUBSET_MANIFEST="${SUBSET_MANIFEST:?Need SUBSET_MANIFEST}"
TASK_ID="${SLURM_ARRAY_TASK_ID:?Need SLURM_ARRAY_TASK_ID}"
IFS=, read -r -a DEPTHS <<< "${DEPTH_LIST:-5,20,100,500}"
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
if [[ ${ALIGN_MAIN:-0} == 1 ]]; then
  alignment_args=(--align-main)
fi
"${ENV_PATH}/bin/python" "${ROOT}/embedding_depth_retrain/run.py" \
  "${alignment_args[@]}" \
  --source-root "${SOURCE_ROOT}" --subset-manifest "${SUBSET_MANIFEST}" \
  --out-dir "${OUT_DIR}" --outer-fold "${FOLD}" --depth "${DEPTH}" --device cuda

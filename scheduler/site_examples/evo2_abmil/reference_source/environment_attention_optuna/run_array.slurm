#!/usr/bin/env bash
#SBATCH -J envAttOpt
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH -t 1-00:00:00

set -euo pipefail

ROOT="${METHOD_BENCHMARK_EXPORT_ROOT:?Need METHOD_BENCHMARK_EXPORT_ROOT}"
RUN_DIR="${RUN_DIR:?Need RUN_DIR}"
TASK_MANIFEST="${TASK_MANIFEST:?Need TASK_MANIFEST}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-${TASK_ID:?Need TASK_ID outside an array}}"
ENV_PATH="${ENV_PATH:?Need ENV_PATH}"

export LD_LIBRARY_PATH="${ENV_PATH}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONNOUSERSITE=1
export TORCH_DISABLE_DYNAMO=1
export PYTHONPATH="${ROOT}/shared"

mkdir -p "${RUN_DIR}/locks"
MANIFEST_HASH="$(sha256sum "${TASK_MANIFEST}" | awk '{print $1}')"
flock "${RUN_DIR}/locks/${MANIFEST_HASH}_task${TASK_ID}.lock" \
  "${ENV_PATH}/bin/python" \
  "${ROOT}/environment_attention_optuna/run_unit.py" \
  --run-dir "${RUN_DIR}" \
  --task-manifest "${TASK_MANIFEST}" \
  --task-id "${TASK_ID}" \
  --device cuda

#!/usr/bin/env bash
#SBATCH -J envAttSat
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH -t 1-00:00:00

set -euo pipefail

ROOT="${METHOD_BENCHMARK_EXPORT_ROOT:?Need METHOD_BENCHMARK_EXPORT_ROOT}"
TASK_MANIFEST="${TASK_MANIFEST:?Need TASK_MANIFEST}"
ENV_PATH="${ENV_PATH:?Need ENV_PATH}"
TASK_ID="${SLURM_ARRAY_TASK_ID:?Need SLURM_ARRAY_TASK_ID}"

export LD_LIBRARY_PATH="${ENV_PATH}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONNOUSERSITE=1
export TORCH_DISABLE_DYNAMO=1
export PYTHONPATH="${ROOT}/reference_source/shared"

"${ENV_PATH}/bin/python" "${ROOT}/seed_ensemble/run_saturation.py" \
  --task-manifest "${TASK_MANIFEST}" --task-id "${TASK_ID}" --device cuda

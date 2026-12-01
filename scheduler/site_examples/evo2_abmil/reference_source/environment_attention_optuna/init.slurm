#!/usr/bin/env bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
set -euo pipefail

ROOT=${METHOD_BENCHMARK_EXPORT_ROOT:?}
ENV_PATH=${ENV_PATH:?}
export LD_LIBRARY_PATH="${ENV_PATH}/lib:${LD_LIBRARY_PATH:-}"
COMMON=(
  --out-dir "${OUT_DIR:?}"
  --modality "${MODALITY:?}"
  --outer-fold "${OUTER_FOLD:?}"
  --metadata "${METADATA:?}"
  --split-manifest "${SPLIT_MANIFEST:?}"
  --primary-seed "${PRIMARY_SEED:?}"
  --sampler-seed "${SAMPLER_SEED:?}"
)
if [[ "$MODALITY" == embedding ]]; then
  SHARED_ASSET_MANIFEST=${SHARED_ASSET_MANIFEST:?}
  mkdir -p "$(dirname "$SHARED_ASSET_MANIFEST")"
  exec 9>"${SHARED_ASSET_MANIFEST}.lock"
  flock 9
  if [[ ! -f "$SHARED_ASSET_MANIFEST" ]]; then
    env -u PYTHONPATH PYTHONNOUSERSITE=1 \
      "$ENV_PATH/bin/python" "$ROOT/environment_attention_optuna/workflow.py" \
      build-assets --run-index "${RUN_INDEX:?}" --output "$SHARED_ASSET_MANIFEST"
  fi
  flock -u 9
  COMMON+=(
    --run-index "${RUN_INDEX:?}"
    --embedding-asset-manifest "$SHARED_ASSET_MANIFEST"
  )
else
  COMMON+=(--reports-dir "${REPORTS_DIR:?}")
fi

env -u PYTHONPATH PYTHONNOUSERSITE=1 \
  "$ENV_PATH/bin/python" "$ROOT/environment_attention_optuna/workflow.py" \
  init "${COMMON[@]}"

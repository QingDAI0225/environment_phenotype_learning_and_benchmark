#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/path_config.sh"

PROJECT="${DNA_LM_ROOT}"
CONDA_BIN_DEFAULT="${CONDA_BIN_DEFAULT:-conda}"
MAMBA_BIN_DEFAULT="${MAMBA_BIN_DEFAULT:-mamba}"
MODE="${1:-ml_full}"
SPEC_DIR="${METHOD_BENCHMARK_EXPORT_ROOT}/env_specs"

ML_ENV_TARGET="${PROJECT}/conda_envs/method_benchmark_ml_v2"
TORCH_ENV_TARGET="${PROJECT}/conda_envs/method_benchmark_torch_cuda_v2"
ATTENTION_OPTUNA_ENV_TARGET="${PROJECT}/conda_envs/method_benchmark_attention_optuna_v1"
SKLEARN_ENV_TARGET="${PROJECT}/conda_envs/method_benchmark_sklearn_v1"
PKG_CACHE_ROOT="${PROJECT}/conda_pkgs_cache"

spec_path_for_mode() {
  local mode="$1"
  case "${mode}" in
    ml_full|xgb_only|sklearn_lda)
      printf '%s\n' "${SPEC_DIR}/ml_env.yml"
      ;;
    mil_torch)
      printf '%s\n' "${SPEC_DIR}/torch_cuda_env.yml"
      ;;
    attention_optuna)
      printf '%s\n' "${SPEC_DIR}/attention_optuna_env.yml"
      ;;
    sklearn_only)
      printf '%s\n' "${SPEC_DIR}/sklearn_env.yml"
      ;;
    *)
      echo "Unknown mode: ${mode}" >&2
      exit 1
      ;;
  esac
}

env_integrity_marker() {
  local env_prefix="$1"
  printf '%s\n' "${env_prefix}/.method_benchmark_env_spec.sha256"
}

spec_sha256() {
  local spec_path="$1"
  sha256sum "${spec_path}" | awk '{print $1}'
}

precheck_env_layout() {
  local env_prefix="$1"
  local mode="$2"

  [[ -d "${env_prefix}" ]] || return 1
  [[ -x "${env_prefix}/bin/python" ]] || return 1
  [[ -f "${env_prefix}/lib/python3.12/encodings/__init__.py" || -f "${env_prefix}/lib/python3.11/encodings/__init__.py" ]] || return 1
  [[ -f "${env_prefix}/conda-meta/history" ]] || return 1

  if [[ "${mode}" == "mil_torch" || "${mode}" == "attention_optuna" ]]; then
    [[ -d "${env_prefix}/lib/python3.12/site-packages/torch" ]] || return 1
    [[ -f "${env_prefix}/lib/python3.12/site-packages/torchgen/model.py" ]] || return 1
  fi
}

check_env_runtime() {
  local env_prefix="$1"
  local mode="$2"
  "${env_prefix}/bin/python" - "${mode}" <<'PY' >/dev/null 2>&1
import os
import sys

mode = sys.argv[1]

import numpy  # noqa: F401
import sklearn  # noqa: F401
from sklearn.linear_model import LogisticRegression  # noqa: F401
from sklearn.preprocessing import StandardScaler  # noqa: F401

if mode == "ml_full":
    from sklearn.decomposition import LatentDirichletAllocation  # noqa: F401
    import matplotlib  # noqa: F401
    import xgboost  # noqa: F401
elif mode == "xgb_only":
    import xgboost  # noqa: F401
elif mode == "sklearn_only":
    pass
elif mode == "sklearn_lda":
    from sklearn.decomposition import LatentDirichletAllocation  # noqa: F401
elif mode in {"mil_torch", "attention_optuna"}:
    os.environ.setdefault("TORCH_DISABLE_DYNAMO", "1")
    os.environ.setdefault("PYTHONNOUSERSITE", "1")
    import torch  # noqa: F401
    import torch.nn as nn
    # CPU-only controller jobs must be able to validate the shared CUDA build.
    # Device availability is checked by the GPU training unit itself.
    cuda_ok = getattr(getattr(torch, "version", None), "cuda", None) is not None
    if not cuda_ok:
        raise SystemExit("torch is not a CUDA-enabled build")
    try:
        import torch._dynamo  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "torch._dynamo":
            raise
        import sys
        import types

        dynamo_stub = types.ModuleType("torch._dynamo")

        def _disable(fn=None, recursive=True):  # noqa: ARG001
            if fn is None:
                def decorator(inner_fn):
                    return inner_fn
                return decorator
            return fn

        dynamo_stub.disable = _disable
        dynamo_stub.graph_break = lambda *args, **kwargs: None
        dynamo_stub.is_compiling = lambda: False
        sys.modules["torch._dynamo"] = dynamo_stub
        setattr(torch, "_dynamo", dynamo_stub)
    model = nn.Linear(4, 2)
    _ = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    if mode == "attention_optuna":
        import optuna  # noqa: F401
else:
    raise SystemExit(f"unknown mode: {mode}")
PY
}

check_env() {
  local env_prefix="$1"
  local mode="$2"
  local spec_path
  local marker_path
  local expected_hash
  local recorded_hash

  spec_path="$(spec_path_for_mode "${mode}")"
  marker_path="$(env_integrity_marker "${env_prefix}")"
  expected_hash="$(spec_sha256 "${spec_path}")"

  precheck_env_layout "${env_prefix}" "${mode}" || return 1
  [[ -f "${marker_path}" ]] || return 1
  recorded_hash="$(<"${marker_path}")"
  [[ "${recorded_hash}" == "${expected_hash}" ]] || return 1
  check_env_runtime "${env_prefix}" "${mode}"
}

write_integrity_marker() {
  local env_prefix="$1"
  local mode="$2"
  local marker_path
  marker_path="$(env_integrity_marker "${env_prefix}")"
  spec_sha256 "$(spec_path_for_mode "${mode}")" > "${marker_path}"
}

rebuild_env() {
  local env_prefix="$1"
  local mode="$2"
  local conda_bin="${CONDA_BIN:-${CONDA_BIN_DEFAULT}}"
  local mamba_bin="${MAMBA_BIN:-${MAMBA_BIN_DEFAULT}}"
  local solver_bin="${conda_bin}"
  local -a solver_extra_args=()
  local env_name
  env_name="$(basename "${env_prefix}")"
  local cache_dir="${CACHE_DIR_OVERRIDE:-${PKG_CACHE_ROOT}/${env_name}_cache_v2}"
  local lock_dir="${PROJECT}/.locks"
  local lock_path="${lock_dir}/${env_name}.lock"
  local spec_path
  spec_path="$(spec_path_for_mode "${mode}")"

  mkdir -p "${lock_dir}"
  mkdir -p "${cache_dir}"
  (
    flock 9
    if check_env "${env_prefix}" "${mode}"; then
      printf '%s\n' "${env_prefix}"
      exit 0
    fi

    export CONDA_PKGS_DIRS="${cache_dir}"

    if [[ -x "${mamba_bin}" ]]; then
      solver_bin="${mamba_bin}"
    fi

    if [[ "${CONDA_OFFLINE:-0}" == "1" ]]; then
      solver_extra_args+=(--offline)
    fi

    rm -rf "${env_prefix}"

    "${solver_bin}" env create "${solver_extra_args[@]}" -y -p "${env_prefix}" -f "${spec_path}" >/dev/null

    precheck_env_layout "${env_prefix}" "${mode}"
    check_env_runtime "${env_prefix}" "${mode}"
    write_integrity_marker "${env_prefix}" "${mode}"
    check_env "${env_prefix}" "${mode}"
    printf '%s\n' "${env_prefix}"
  ) 9>"${lock_path}"
}

case "${MODE}" in
  ml_full|xgb_only|sklearn_lda)
    TARGET_ENV="${ML_ENV_TARGET}"
    ;;
  mil_torch)
    TARGET_ENV="${TORCH_ENV_TARGET}"
    ;;
  attention_optuna)
    TARGET_ENV="${ATTENTION_OPTUNA_ENV_TARGET}"
    ;;
  sklearn_only)
    TARGET_ENV="${SKLEARN_ENV_TARGET}"
    ;;
  *)
    echo "Unknown mode: ${MODE}" >&2
    exit 1
    ;;
esac

if check_env "${TARGET_ENV}" "${MODE}"; then
  printf '%s\n' "${TARGET_ENV}"
  exit 0
fi

rebuild_env "${TARGET_ENV}" "${MODE}"

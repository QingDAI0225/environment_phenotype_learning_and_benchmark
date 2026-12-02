#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/path_config.sh"

check_env_runtime() {
  local env_prefix="$1"
  local mode="$2"
  env -u PYTHONPATH PYTHONNOUSERSITE=1 "${env_prefix}/bin/python" - "${mode}" <<'PY' >/dev/null 2>&1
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
elif mode in {"ml", "sklearn_only"}:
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


mode="${1:-ml_full}"
case "$mode" in
  ml|ml_full|xgb_only|sklearn_lda) name=method_benchmark_ml_v2; spec=locks/kmeans_xgb_conda_explicit.txt ;;
  mil_torch) name=method_benchmark_torch_cuda_v2; spec=locks/evo2_abmil_conda_explicit.txt ;;
  attention_optuna) name=method_benchmark_attention_optuna_v1; spec=evo2_abmil/reference_source/env_specs/attention_optuna_env.yml ;;
  sklearn_only) name=method_benchmark_sklearn_v1; spec=locks/taxonomy_ml_conda_explicit.txt ;;
  *) echo "Unknown environment mode: $mode" >&2; exit 2 ;;
esac

use_env() {
  [[ -x "$1/bin/python" ]] && check_env_runtime "$1" "$mode"
}

if [[ -n "${ENV_PATH:-}" ]]; then
  use_env "$ENV_PATH" || { echo "ENV_PATH does not supply the $mode runtime: $ENV_PATH" >&2; exit 1; }
  printf '%s\n' "$ENV_PATH"
  exit 0
fi
if [[ -n "${CONDA_PREFIX:-}" ]] && use_env "$CONDA_PREFIX"; then
  printf '%s\n' "$CONDA_PREFIX"
  exit 0
fi

target="$DNA_LM_ROOT/conda_envs/$name"
spec="$METHOD_BENCHMARK_EXPORT_ROOT/$spec"
mkdir -p "$DNA_LM_ROOT/.locks"
exec 9>"$DNA_LM_ROOT/.locks/$name.lock"
flock 9
if [[ -e "$target" || -L "$target" ]]; then
  use_env "$target" || { echo "Existing prefix failed the $mode runtime check: $target. Set ENV_PATH to a compatible environment." >&2; exit 1; }
else
  [[ -r "$spec" ]] || { echo "Missing environment specification: $spec" >&2; exit 1; }
  solver="${MAMBA_BIN:-${CONDA_BIN:-${CONDA_BIN_DEFAULT:-conda}}}"
  args=()
  if [[ "${CONDA_OFFLINE:-0}" == 1 ]]; then args+=(--offline); fi
  if [[ -n "${CACHE_DIR_OVERRIDE:-}" ]]; then export CONDA_PKGS_DIRS="$CACHE_DIR_OVERRIDE"; fi
  mkdir -p "$(dirname "$target")"
  if [[ "$spec" == *.yml ]]; then
    "$solver" env create "${args[@]}" -y -p "$target" -f "$spec" >&2
  else
    "$solver" create "${args[@]}" -y -p "$target" --file "$spec" >&2
  fi
  use_env "$target" || { echo "Installed prefix failed the $mode runtime check: $target" >&2; exit 1; }
fi
printf '%s\n' "$target"

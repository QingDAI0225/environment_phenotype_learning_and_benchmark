#!/usr/bin/env bash
#SBATCH --job-name=evoABMIablAgg
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/ablation_aggregate_%j.out
#SBATCH --error=slurm_logs/ablation_aggregate_%j.err
set -euo pipefail
BENCHMARK_REPO="${BENCHMARK_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
PROJECT_ROOT="${PROJECT_ROOT:-${BENCHMARK_WORKSPACE:-${SLURM_SUBMIT_DIR:-$PWD}}}"
export PROJECT_ROOT
PROJECT=${PROJECT_ROOT}
BASE="$PROJECT/embedding_results/method_benchmark_data_20260503/analyses"
ROOT="${BENCHMARK_REPO}/evo2_abmil"
METHOD="${ABLATION_METHOD:?Set ABLATION_METHOD=mean_pooling or tnf_abmil}"
export ABMIL_REFERENCE_ROOT="$ROOT/reference_source"
ENV_PATH="${ENV_PATH:-$(bash "$BENCHMARK_REPO/scheduler/site_examples/shared/resolve_method_benchmark_env.sh" attention_optuna)}"
export LD_LIBRARY_PATH="$ENV_PATH/lib:${LD_LIBRARY_PATH:-}"
export PYTHONNOUSERSITE=1 TORCH_DISABLE_DYNAMO=1
export PYTHONPATH="$ROOT/reference_source/shared:$ROOT/reference_source/attention_mil:$ROOT/reference_source/environment_attention_optuna"
exec "$ENV_PATH/bin/python" "$ROOT/embedding_depth_retrain/aggregate_ablation_matched.py" \
  --method "$METHOD" \
  --units-root "$BASE/ont_evo2_depth/matched_controls" \
  --source-root "$BASE/ont_evo2_depth/matched_10_train" \
  --out-dir "$BASE/ont_evo2_depth/matched_controls/aggregate"

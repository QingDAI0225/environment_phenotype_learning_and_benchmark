#!/usr/bin/env bash
#SBATCH --job-name=evoABMILmatched10
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm_logs/matched10_%A_%a.out
#SBATCH --error=slurm_logs/matched10_%A_%a.err
set -euo pipefail
BENCHMARK_REPO="${BENCHMARK_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
PROJECT_ROOT="${PROJECT_ROOT:-${BENCHMARK_WORKSPACE:-${SLURM_SUBMIT_DIR:-$PWD}}}"
export PROJECT_ROOT
PROJECT=${PROJECT_ROOT}
BASE="$PROJECT/embedding_results/method_benchmark_data_20260503"
ROOT="${BENCHMARK_REPO}/evo2_abmil"
TASK_ID="${SLURM_ARRAY_TASK_ID:?}"
(( TASK_ID >= 1 && TASK_ID <= 540 )) || exit 2
DEPTHS=(5 10 20 50 100 300 500 1000 1500)
TASK=$((TASK_ID - 1))
DEPTH="${DEPTHS[$((TASK / 60))]}"
FOLD=$((TASK / 10 % 6 + 1))
TRAIN_REP=$((TASK % 10 + 1))
export ABMIL_REFERENCE_ROOT="$ROOT/reference_source"
ENV_PATH="${ENV_PATH:-$(bash "$BENCHMARK_REPO/scheduler/site_examples/shared/resolve_method_benchmark_env.sh" attention_optuna)}"
export LD_LIBRARY_PATH="$ENV_PATH/lib:${LD_LIBRARY_PATH:-}"
export PYTHONNOUSERSITE=1 TORCH_DISABLE_DYNAMO=1
export PYTHONPATH="$ROOT/reference_source/shared:$ROOT/reference_source/attention_mil:$ROOT/reference_source/environment_attention_optuna"
exec "$ENV_PATH/bin/python" "$ROOT/embedding_depth_retrain/extend_matched_ensemble.py" \
  --asset-manifest "${ASSET_MANIFEST:?Set ASSET_MANIFEST to the ONT read embedding index}" --run-index "${RUN_INDEX:-$BENCHMARK_REPO/metadata/core_run_index_subset.tsv}" \
  --subset-manifest "$BASE/analyses/ont_read_subsets/subsets_nine.tsv" \
  --matched-root "$BASE/analyses/ont_evo2_depth/matched_10_train" \
  --out-dir "$BASE/analyses/ont_evo2_depth/matched_10seed_extension" \
  --outer-fold "$FOLD" --depth "$DEPTH" --train-replicate "$TRAIN_REP" \
  --trials 56 --device cuda

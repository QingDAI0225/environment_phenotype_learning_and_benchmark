#!/usr/bin/env bash
#SBATCH --job-name=evoABMIablation
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm_logs/ablation_%A_%a.out
#SBATCH --error=slurm_logs/ablation_%A_%a.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
PROJECT=${PROJECT_ROOT}
BASE="$PROJECT/embedding_results/method_benchmark_data_20260503/analyses"
ROOT="$PROJECT/git_export/metagenomic_environment_benchmark_release/evo2_abmil"
ENV_PATH="$PROJECT/conda_envs/method_benchmark_attention_optuna_v1"
METHOD="${ABLATION_METHOD:?Set ABLATION_METHOD=mean_pooling or tnf_abmil}"
[[ "$METHOD" == mean_pooling || "$METHOD" == tnf_abmil ]] || exit 2
TASK_ID="${SLURM_ARRAY_TASK_ID:?}"
(( TASK_ID >= 1 && TASK_ID <= 546 )) || exit 2
if (( TASK_ID <= 540 )); then
  DEPTHS=(5 10 20 50 100 300 500 1000 1500)
  TASK=$((TASK_ID - 1))
  DEPTH="${DEPTHS[$((TASK / 60))]}"
  FOLD=$((TASK / 10 % 6 + 1))
  TRAIN_REP=$((TASK % 10 + 1))
  SUBSET="$BASE/abmil_reconstructed_index_parity_v1/frozen_inputs/subsets_nine.tsv"
else
  DEPTH=2000
  FOLD=$((TASK_ID - 540))
  TRAIN_REP=1
  SUBSET="$BASE/abmil_reconstructed_index_parity_v1/frozen_inputs/subsets_2000.tsv"
fi
export ABMIL_REFERENCE_ROOT="$ROOT/reference_source"
export EXPECTED_RUN_INDEX_SHA256=1609fabeb41760a579fdf09cda2df352ad57ef179841a1ce03a4a7c46348fb54
export LD_LIBRARY_PATH="$ENV_PATH/lib:${LD_LIBRARY_PATH:-}"
export PYTHONNOUSERSITE=1 TORCH_DISABLE_DYNAMO=1
export PYTHONPATH="$ROOT/reference_source/shared:$ROOT/reference_source/attention_mil:$ROOT/reference_source/environment_attention_optuna"
exec "$ENV_PATH/bin/python" "$ROOT/embedding_depth_retrain/run_ablation_matched.py" \
  --method "$METHOD" \
  --source-root "$BASE/environment_attention_optuna_expanded56_v2/embedding" \
  --selected-root "$BASE/abmil_reconstructed_index_parity_v1/matched_10_train" \
  --subset-manifest "$SUBSET" \
  --tnf-root "$BASE/tnf_abmil_matched_ablation_v1" \
  --out-dir "$BASE/abmil_reconstructed_index_parity_v1/ablation_matched_10_train_v1" \
  --outer-fold "$FOLD" --depth "$DEPTH" --train-replicate "$TRAIN_REP" --device cuda

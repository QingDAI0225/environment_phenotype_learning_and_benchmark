#!/usr/bin/env bash
#SBATCH --job-name=evoABMIablAgg
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/ablation_aggregate_%j.out
#SBATCH --error=slurm_logs/ablation_aggregate_%j.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
PROJECT=${PROJECT_ROOT}
BASE="$PROJECT/embedding_results/method_benchmark_data_20260503/analyses"
ROOT="$PROJECT/git_export/metagenomic_environment_benchmark_release/evo2_abmil"
ENV_PATH="$PROJECT/conda_envs/method_benchmark_attention_optuna_v1"
METHOD="${ABLATION_METHOD:?Set ABLATION_METHOD=mean_pooling or tnf_abmil}"
export ABMIL_REFERENCE_ROOT="$ROOT/reference_source"
export LD_LIBRARY_PATH="$ENV_PATH/lib:${LD_LIBRARY_PATH:-}"
export PYTHONNOUSERSITE=1 TORCH_DISABLE_DYNAMO=1
export PYTHONPATH="$ROOT/reference_source/shared:$ROOT/reference_source/attention_mil:$ROOT/reference_source/environment_attention_optuna"
exec "$ENV_PATH/bin/python" "$ROOT/embedding_depth_retrain/aggregate_ablation_matched.py" \
  --method "$METHOD" \
  --units-root "$BASE/abmil_reconstructed_index_parity_v1/ablation_matched_10_train_v1" \
  --source-root "$BASE/abmil_reconstructed_index_parity_v1/matched_10_train" \
  --out-dir "$BASE/abmil_reconstructed_index_parity_v1/ablation_matched_10_train_v1/aggregate"

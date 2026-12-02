#!/usr/bin/env bash
#SBATCH -J taxMatchedABMIL
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH -t 48:00:00
#SBATCH -o slurm_logs/fit_abmil_%A_%a.out
#SBATCH -e slurm_logs/fit_abmil_%A_%a.err
set -euo pipefail
BENCHMARK_REPO="${BENCHMARK_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
PROJECT_ROOT="${PROJECT_ROOT:-${BENCHMARK_WORKSPACE:-${SLURM_SUBMIT_DIR:-$PWD}}}"
export PROJECT_ROOT
: "${DEPTH_SET:?}" "${SLURM_ARRAY_TASK_ID:?}"
PROJECT=${PROJECT_ROOT}
ROOT=$PROJECT/embedding_results/method_benchmark_data_20260503/analyses/ont_taxonomy_matched_depth
source "$BENCHMARK_REPO/scheduler/site_examples/shared/matched_depth_task.sh"
REPORT_ROOT="$ROOT/reports_$DEPTH_SET"
test -f "$REPORT_ROOT/REPORTS_COMPLETE.json"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4
export PYTHONPATH="${BENCHMARK_REPO}/evo2_abmil:${BENCHMARK_REPO}"
ENV_PATH="${ENV_PATH:-$(bash "$BENCHMARK_REPO/scheduler/site_examples/shared/resolve_method_benchmark_env.sh" attention_optuna)}"
exec "$ENV_PATH/bin/python" "${BENCHMARK_REPO}/taxonomy/matched_depth_retrain/taxonomy_abmil.py" \
  --depth "$DEPTH" --rank "${RANK:-species}" --outer-fold "$FOLD" --train-replicate "$TRAIN_REP" \
  --subset-manifest "$REPORT_ROOT/sampled_read_id_manifest.tsv" --report-root "$REPORT_ROOT" \
  --out-dir "$ROOT/results" --align-main --trials 28 --device cuda

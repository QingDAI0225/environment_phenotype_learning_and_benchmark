#!/usr/bin/env bash
#SBATCH -J taxMatchedClassical
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 24:00:00
#SBATCH -o slurm_logs/fit_classical_%A_%a.out
#SBATCH -e slurm_logs/fit_classical_%A_%a.err
set -euo pipefail
BENCHMARK_REPO="${BENCHMARK_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
PROJECT_ROOT="${PROJECT_ROOT:-${BENCHMARK_WORKSPACE:-${SLURM_SUBMIT_DIR:-$PWD}}}"
export PROJECT_ROOT
: "${METHOD:?}" "${DEPTH_SET:?}" "${SLURM_ARRAY_TASK_ID:?}"
PROJECT=${PROJECT_ROOT}
ROOT=$PROJECT/embedding_results/method_benchmark_data_20260503/analyses/ont_taxonomy_matched_depth
case "$METHOD" in
  xgb) RANK=family; runtime=xgb_only ;;
  elastic_net) RANK=species; runtime=ml ;;
  *) exit 2 ;;
esac
source "$BENCHMARK_REPO/scheduler/site_examples/shared/matched_depth_task.sh"
REPORT_ROOT="$ROOT/reports_$DEPTH_SET"
test -f "$REPORT_ROOT/REPORTS_COMPLETE.json"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4
unset PYTHONPATH
ENV_PATH="${ENV_PATH:-$(bash "$BENCHMARK_REPO/scheduler/site_examples/shared/resolve_method_benchmark_env.sh" "$runtime")}"
exec "$ENV_PATH/bin/python" "${BENCHMARK_REPO}/taxonomy/matched_depth_retrain/classical.py" \
  --method "$METHOD" --rank "$RANK" --depth "$DEPTH" --outer-fold "$FOLD" \
  --train-replicate "$TRAIN_REP" \
  --subset-manifest "$REPORT_ROOT/sampled_read_id_manifest.tsv" \
  --report-root "$REPORT_ROOT" --out-dir "$ROOT/results" --align-main \
  --xgb-random-trials 64 --enet-max-iter 20000 --xgb-jobs 4

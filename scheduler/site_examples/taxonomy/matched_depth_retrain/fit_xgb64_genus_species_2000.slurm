#!/usr/bin/env bash
#SBATCH --job-name=taxXGB64GenoSpec
#SBATCH --array=1-12%4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/xgb64_genus_species_2000_%A_%a.out
#SBATCH --error=slurm_logs/xgb64_genus_species_2000_%A_%a.err
set -euo pipefail
BENCHMARK_REPO="${BENCHMARK_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
PROJECT_ROOT="${PROJECT_ROOT:-${BENCHMARK_WORKSPACE:-${SLURM_SUBMIT_DIR:-$PWD}}}"
export PROJECT_ROOT

PROJECT=${PROJECT_ROOT}
ROOT="$PROJECT/embedding_results/method_benchmark_data_20260503/analyses/ont_taxonomy_matched_depth"
TASK=$((SLURM_ARRAY_TASK_ID - 1))
RANKS=(genus species)
RANK="${RANKS[$((TASK / 6))]}"
FOLD=$((TASK % 6 + 1))
test -f "$ROOT/reports_2000/REPORTS_COMPLETE.json"

export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4
unset PYTHONPATH
ENV_PATH="${ENV_PATH:-$(bash "$BENCHMARK_REPO/scheduler/site_examples/shared/resolve_method_benchmark_env.sh" xgb_only)}"
exec "$ENV_PATH/bin/python" \
  "${BENCHMARK_REPO}/taxonomy/matched_depth_retrain/classical.py" \
  --method xgb --rank "$RANK" --depth 2000 --outer-fold "$FOLD" \
  --train-replicate 1 \
  --subset-manifest "$ROOT/reports_2000/sampled_read_id_manifest.tsv" \
  --report-root "$ROOT/reports_2000" --out-dir "$ROOT/results" \
  --align-main --xgb-random-trials 64 --enet-max-iter 20000 --xgb-jobs 4

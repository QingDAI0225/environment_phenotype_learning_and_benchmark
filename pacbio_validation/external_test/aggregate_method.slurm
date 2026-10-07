#!/usr/bin/env bash
#SBATCH --job-name=pacbioAgg
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/aggregate_%j.out
#SBATCH --error=slurm_logs/aggregate_%j.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
CODE="$ROOT/git_export/metagenomic_environment_benchmark_release/challenging_panel"
OUT="$ROOT/pacbio_validation/external_test"
METHOD="${METHOD:?method required}"
SEEDS="${SEEDS_PER_CONFIG:-3}"
PREDICTION_METHOD="${PREDICTION_METHOD:-$METHOD}"
PREDICTION_GLOB="${PREDICTION_GLOB:-members/member_*/predictions.tsv}"
export PYTHONPATH="$CODE:${PYTHONPATH:-}"
"$ROOT/conda_envs/method_benchmark_ml_v2/bin/python" "$CODE/aggregate_predictions.py" \
  --method "$METHOD" \
  --panel-metadata "$OUT/taxonomy/kraken2_frag4000_biosample_manifest.tsv" \
  --prediction-root "$OUT/$PREDICTION_METHOD" --glob "$PREDICTION_GLOB" \
  --expected-configs 6 --seeds-per-config "$SEEDS" \
  --out-dir "$OUT/$METHOD/ensemble"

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
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT

PROJECT=${PROJECT_ROOT}
ROOT="$PROJECT/embedding_results/method_benchmark_data_20260503/analyses/taxonomy_training_matched_fullpluspfp_v1"
TASK=$((SLURM_ARRAY_TASK_ID - 1))
RANKS=(genus species)
RANK="${RANKS[$((TASK / 6))]}"
FOLD=$((TASK % 6 + 1))
test -f "$ROOT/reports_2000/REPORTS_COMPLETE.json"

export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4
unset PYTHONPATH
exec "$PROJECT/conda_envs/method_benchmark_ml_v2/bin/python" \
  "$PROJECT/git_export/metagenomic_environment_benchmark_release/taxonomy/matched_depth_retrain/classical.py" \
  --method xgb --rank "$RANK" --depth 2000 --outer-fold "$FOLD" \
  --train-replicate 1 --source-root "$ROOT/source_compat" \
  --subset-manifest "$ROOT/reports_2000/sampled_read_id_manifest.tsv" \
  --report-root "$ROOT/reports_2000" --out-dir "$ROOT/results" \
  --align-main --xgb-random-trials 64 --enet-max-iter 20000 --xgb-jobs 4

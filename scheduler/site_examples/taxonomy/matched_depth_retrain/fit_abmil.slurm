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
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
: "${DEPTH_SET:?}" "${SLURM_ARRAY_TASK_ID:?}"
PROJECT=${PROJECT_ROOT}
ROOT=$PROJECT/embedding_results/method_benchmark_data_20260503/analyses/taxonomy_training_matched_fullpluspfp_v1
TASK=$((SLURM_ARRAY_TASK_ID-1))
TRAIN_REP=$((TASK%10+1))
FOLD=$((TASK/10%6+1))
if [[ $DEPTH_SET == 2000 ]]; then DEPTH=2000; REPORT_ROOT=$ROOT/reports_2000
elif [[ $DEPTH_SET == low9 ]]; then
  DEPTHS=(5 10 20 50 100 300 500 1000 1500)
  DEPTH=${DEPTHS[$((TASK/60))]}; REPORT_ROOT=$ROOT/reports_low9
else exit 2; fi
test -f "$REPORT_ROOT/REPORTS_COMPLETE.json"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4
export PYTHONPATH="$PROJECT/git_export/metagenomic_environment_benchmark_release/evo2_abmil:$PROJECT/git_export/metagenomic_environment_benchmark_release"
exec "$PROJECT/conda_envs/method_benchmark_attention_optuna_v1/bin/python" "$PROJECT/git_export/metagenomic_environment_benchmark_release/taxonomy/matched_depth_retrain/taxonomy_abmil.py" \
  --depth "$DEPTH" --rank "${RANK:-species}" --outer-fold "$FOLD" --train-replicate "$TRAIN_REP" \
  --source-root "$ROOT/source_compat" \
  --subset-manifest "$REPORT_ROOT/sampled_read_id_manifest.tsv" --report-root "$REPORT_ROOT" \
  --out-dir "$ROOT/results" --align-main --trials 28 --device cuda

#!/usr/bin/env bash
#SBATCH --job-name=finalABMILJoint
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/final_abmil_joint_%j_%a.out
#SBATCH --error=slurm_logs/final_abmil_joint_%j_%a.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
DATA="$ROOT/embedding_results/method_benchmark_data_20260503"
RESULT="$DATA/analyses/final_fusion_2000_v1/genus/abmil"
CODE="$ROOT/git_export/metagenomic_environment_benchmark_release/fusion/abmil_joint"
TAX="$DATA/analyses/taxonomy_training_matched_fullpluspfp_v1/reports_2000"
PACKED="$DATA/feature_cache/anchor_allocation_shift0_l20_4kb_l2_seed20260819_schema2"
PCA="$DATA/analyses/taxonomy_embedding_attention_mil_joint_residual_canonical_v3/pca_cache"
META="$ROOT/git_export/metagenomic_environment_benchmark_release/metadata/core_samples.tsv"
SPLIT="$DATA/analyses/abmil_main_reproduction_v1/source/metadata/core_project_nested_splits.tsv"
PY="$ROOT/conda_envs/taxonomy_embedding_attention_mil/bin/python"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4
unset PYTHONPATH
phase=${1:?}
case "$phase" in
  prepare)
    exec "$PY" "$CODE/prepare.py" --metadata "$META" --split-manifest "$SPLIT" \
      --reports-dir "$TAX" --packed-dir "$PACKED" \
      --candidate-panel "$CODE/candidate_panel.tsv" \
      --taxonomy-candidate-panel "$CODE/taxonomy_candidate_panel.tsv" \
      --out-dir "$RESULT/joint"
    ;;
  audit)
    exec "$PY" "$CODE/audit_pca_reuse.py" --metadata "$META" --reports-dir "$TAX" \
      --packed-dir "$PACKED" --pca-cache-dir "$PCA" \
      --output "$RESULT/PCA_REUSE_AUDIT.json"
    ;;
  inner)
    test -s "$RESULT/PCA_REUSE_AUDIT.json"
    exec "$PY" "$CODE/run.py" --phase inner --outer-fold "${FUSION_OUTER_FOLD:?}" \
      --task-index "${SLURM_ARRAY_TASK_ID:?}" --metadata "$META" \
      --split-manifest "$SPLIT" --reports-dir "$TAX" --packed-dir "$PACKED" \
      --candidate-panel "$CODE/candidate_panel.tsv" \
      --taxonomy-candidate-panel "$CODE/taxonomy_candidate_panel.tsv" \
      --result-root "$RESULT/joint" --pca-cache-dir "$PCA" --device cuda
    ;;
  *) exit 2 ;;
esac

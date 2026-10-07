#!/usr/bin/env bash
#SBATCH --job-name=ontEmbBase
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=24:00:00
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
CODE="${ROOT}/git_export/metagenomic_environment_benchmark_release"
DATA="${ROOT}/embedding_results/method_benchmark_data_20260503"
OUT="${DATA}/analyses/challenging_panel_current_v1"
METHOD="${METHOD:?method required}"
PY="${ROOT}/conda_envs/method_benchmark_ml_v2/bin/python"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
PYTHONPATH="${CODE}/challenging_panel:${PYTHONPATH:-}" "${PY}" "${CODE}/challenging_panel/embedding_baseline_member.py" \
  --method "${METHOD}" --task-manifest "${OUT}/inputs/${METHOD}_members.tsv" \
  --task-id "${SLURM_ARRAY_TASK_ID}" \
  --core-packed "${DATA}/feature_cache/anchor_allocation_shift0_l20_4kb_l2_seed20260819_schema2" \
  --panel-packed "${DATA}/analyses/anchor_allocation_challenging_panel_v1/packed_panel" \
  --pca-cache "${DATA}/analyses/challenging_panel_fullcore_refit_stability_v2/embedding_pca_cache" \
  --out-root "${OUT}"

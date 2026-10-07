#!/usr/bin/env bash
#SBATCH --job-name=ontABMILfinal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
CODE="${ROOT}/git_export/metagenomic_environment_benchmark_release"
DATA="${ROOT}/embedding_results/method_benchmark_data_20260503"
OUT="${DATA}/analyses/challenging_panel_current_v1"
METHOD="${METHOD:?method required}"
TASK="${SLURM_ARRAY_TASK_ID:?array task required}"
PY="${ROOT}/conda_envs/method_benchmark_attention_optuna_v1/bin/python"
args=(--method-name "${METHOD}" --task-manifest "${OUT}/inputs/${METHOD}_members.tsv"
      --task-id "${TASK}" --core-metadata "${CODE}/metadata/core_samples.tsv"
      --panel-metadata "${CODE}/metadata/outer_panel_samples.tsv" --out-root "${OUT}" --device cuda)
if [[ "${METHOD}" == evo2_abmil_10seed ]]; then
  args+=(--modality embedding --pca-cache "${DATA}/analyses/challenging_panel_fullcore_refit_stability_v2/embedding_pca_cache")
else
  RANK="${RANK:?rank required for taxonomy ABMIL}"
  args+=(--modality taxonomy \
    --core-reports "${DATA}/analyses/taxonomy_pinned_kraken_reproduction_v1/abmil_reports/${RANK}" \
    --panel-reports "${OUT}/abmil_reports/${RANK}")
fi
PYTHONPATH="${CODE}/challenging_panel:${PYTHONPATH:-}" "${PY}" "${CODE}/challenging_panel/attention_member.py" "${args[@]}"

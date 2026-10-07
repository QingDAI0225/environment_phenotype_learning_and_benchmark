#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
CODE="${ROOT}/git_export/metagenomic_environment_benchmark_release/challenging_panel"
OUT="${ROOT}/embedding_results/method_benchmark_data_20260503/analyses/challenging_panel_current_v1"
KRAKEN_JOB="${1:?Pass Kraken2 array job ID}"
mkdir -p "${OUT}/slurm_logs"
JOBS="${OUT}/taxonomy_jobs.tsv"
[[ ! -e "${JOBS}" ]] || { echo "Already submitted: ${JOBS}" >&2; exit 1; }
printf 'stage\tjob_id\tdependency\n' >"${JOBS}"
summary=$(sbatch --parsable --dependency="afterok:${KRAKEN_JOB}" \
  --output="${OUT}/slurm_logs/taxonomy_summary_%j.out" --error="${OUT}/slurm_logs/taxonomy_summary_%j.err" \
  "${CODE}/summarize_taxonomy.slurm")
printf 'summary\t%s\t%s\n' "${summary}" "${KRAKEN_JOB}" >>"${JOBS}"
for method in xgb enet; do
  for rank in family genus species; do
    name="${method}_${rank}"
    member=$(sbatch --parsable --dependency="afterok:${summary}" \
      --array=1-18%6 --export="ALL,METHOD=${method},RANK=${rank}" \
      --output="${OUT}/slurm_logs/${name}_%A_%a.out" --error="${OUT}/slurm_logs/${name}_%A_%a.err" \
      "${CODE}/taxonomy_member.slurm")
    printf '%s_members\t%s\t%s\n' "${name}" "${member}" "${summary}" >>"${JOBS}"
    agg=$(sbatch --parsable --dependency="afterok:${member}" \
      --export="ALL,METHOD=${name}" --output="${OUT}/slurm_logs/${name}_aggregate_%j.out" \
      --error="${OUT}/slurm_logs/${name}_aggregate_%j.err" "${CODE}/aggregate.slurm")
    printf '%s_aggregate\t%s\t%s\n' "${name}" "${agg}" "${member}" >>"${JOBS}"
  done
done
cat "${JOBS}"

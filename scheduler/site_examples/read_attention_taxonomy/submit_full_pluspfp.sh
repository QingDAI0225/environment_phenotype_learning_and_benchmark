#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="${BENCHMARK_WORKSPACE:-${PROJECT_ROOT:-$PWD}}"
export PROJECT_ROOT


SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BENCHMARK_REPO=$(cd "${SCRIPT_DIR}/../../.." && pwd)
export BENCHMARK_REPO
DATA_ROOT=${DATA_ROOT:-${PROJECT_ROOT}/embedding_results/method_benchmark_data_20260503}
OUT_DIR=${OUT_DIR:-${DATA_ROOT}/analyses/ont_kraken2}
DB_STORE=${DB_STORE:-${PROJECT_ROOT}/reference/kraken2}
DB_ROOT=${DB_ROOT:-${PROJECT_ROOT}/reference/kraken2/k2_pluspfp_full_20260226}
SOURCE_FASTAS=${SOURCE_FASTAS:-${PROJECT_ROOT}/ont_fastas}
MD5_MANIFEST=${MD5_MANIFEST:-${BENCHMARK_REPO}/metadata/core_fasta_md5.tsv}
ACCOUNT=${ACCOUNT:-}
PARTITION=${PARTITION:-}
ARRAY_THROTTLE=${ARRAY_THROTTLE:-4}
SCHED_ARGS=()
[[ -n "${ACCOUNT}" ]] && SCHED_ARGS+=(-A "${ACCOUNT}")
[[ -n "${PARTITION}" ]] && SCHED_ARGS+=(-p "${PARTITION}")

[[ -f ${MD5_MANIFEST} && -d ${SOURCE_FASTAS} ]] || {
  printf '[ERROR] missing audited core FASTAs or MD5 manifest\n' >&2
  exit 1
}
if [[ -e ${OUT_DIR}/jobs.tsv ]]; then
  printf '[ERROR] existing submission record: %s/jobs.tsv\n' "${OUT_DIR}" >&2
  exit 1
fi
if [[ ${DRY_RUN:-0} == 1 ]]; then
  printf 'database=%s\noutput=%s\naccount=%s partition=%s throttle=%s\n' \
    "${DB_ROOT}" "${OUT_DIR}" "${ACCOUNT}" "${PARTITION}" "${ARRAY_THROTTLE}"
  printf 'stages=download_and_verify_164GiB_reference,verify_150_fastas,smoke_1,full_2_to_150,audit\n'
  exit 0
fi

mkdir -p "${OUT_DIR}/logs"
export OUT_DIR DB_STORE DB_ROOT SOURCE_FASTAS MD5_MANIFEST
export METHOD_BENCHMARK_DATA_ROOT=${DATA_ROOT}
export METHOD_BENCHMARK_EXPORT_ROOT=${BENCHMARK_REPO}

printf 'stage\tjob_id\tdependency\n' > "${OUT_DIR}/jobs.tsv"
db_job=$(sbatch --parsable "${SCHED_ARGS[@]}" \
  -o "${OUT_DIR}/logs/database_%j.out" -e "${OUT_DIR}/logs/database_%j.err" \
  --export=ALL "${SCRIPT_DIR}/prepare_fixed_pluspfp_20260226.slurm")
db_job=${db_job%%;*}
printf 'database\t%s\t\n' "${db_job}" >> "${OUT_DIR}/jobs.tsv"
input_job=$(sbatch --parsable "${SCHED_ARGS[@]}" \
  -o "${OUT_DIR}/logs/inputs_%j.out" -e "${OUT_DIR}/logs/inputs_%j.err" \
  --export=ALL "${SCRIPT_DIR}/prepare_full_pluspfp_inputs.slurm")
input_job=${input_job%%;*}
printf 'inputs\t%s\t\n' "${input_job}" >> "${OUT_DIR}/jobs.tsv"
smoke_job=$(sbatch --parsable "${SCHED_ARGS[@]}" \
  --dependency="afterok:${db_job}:${input_job}" --array=1 \
  -o "${OUT_DIR}/logs/smoke_%A_%a.out" -e "${OUT_DIR}/logs/smoke_%A_%a.err" \
  --export=ALL "${SCRIPT_DIR}/run_full_pluspfp_sample.slurm")
smoke_job=${smoke_job%%;*}
printf 'smoke\t%s\tafterok:%s:%s\n' "${smoke_job}" "${db_job}" "${input_job}" >> "${OUT_DIR}/jobs.tsv"
array_job=$(sbatch --parsable "${SCHED_ARGS[@]}" \
  --dependency="afterok:${smoke_job}" --array="2-150%${ARRAY_THROTTLE}" \
  -o "${OUT_DIR}/logs/reads_%A_%a.out" -e "${OUT_DIR}/logs/reads_%A_%a.err" \
  --export=ALL "${SCRIPT_DIR}/run_full_pluspfp_sample.slurm")
array_job=${array_job%%;*}
printf 'remaining_reads\t%s\tafterok:%s\n' "${array_job}" "${smoke_job}" >> "${OUT_DIR}/jobs.tsv"
audit_job=$(sbatch --parsable "${SCHED_ARGS[@]}" \
  --dependency="afterok:${array_job}" \
  -o "${OUT_DIR}/logs/audit_%j.out" -e "${OUT_DIR}/logs/audit_%j.err" \
  --export=ALL "${SCRIPT_DIR}/audit_outputs.slurm")
audit_job=${audit_job%%;*}
printf 'audit\t%s\tafterok:%s\n' "${audit_job}" "${array_job}" >> "${OUT_DIR}/jobs.tsv"
printf '[SUBMITTED] %s\n' "${OUT_DIR}/jobs.tsv"

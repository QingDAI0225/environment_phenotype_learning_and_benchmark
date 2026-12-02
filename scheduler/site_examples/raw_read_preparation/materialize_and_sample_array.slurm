#!/usr/bin/env bash
#SBATCH -J env4k_sample
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 6
#SBATCH --mem=32G
#SBATCH -t 24:00:00

set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${BENCHMARK_WORKSPACE:-${SLURM_SUBMIT_DIR:-$PWD}}}"
export PROJECT_ROOT

BENCHMARK_REPO="${BENCHMARK_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
SELECTED_RUNS="${SELECTED_RUNS:-$BENCHMARK_REPO/metadata/core_samples.tsv}"
OUT_DIR="${ONT_FRAGMENT_DIR:-${OUT_DIR:-$PROJECT_ROOT/ont_fragments}}"
TASK_ID="${SLURM_ARRAY_TASK_ID:?submit this script as an array}"
MATERIALIZE_MODE="${MATERIALIZE_MODE:-prefetch}"
AWS_REMOTE="${AWS_REMOTE:-}"

export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-${PROJECT_ROOT}/.apptainer_cache}"
export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-/tmp/${USER}-rclone-${SLURM_JOB_ID:-manual}}"
mkdir -p "${APPTAINER_CACHEDIR}" "${APPTAINER_TMPDIR}"

module load SRA-Toolkit/3.0.0-rhel8

field_for_task() {
  local field="$1"
  awk -F '\t' -v task="${TASK_ID}" -v field="${field}" '
    NR == 1 {for (i=1; i<=NF; i++) {gsub(/\r/, "", $i); h[$i]=i}; next}
    NR == task + 1 {if (field in h) {v=$h[field]; gsub(/\r/, "", v); print v}; exit}
  ' "${SELECTED_RUNS}"
}

RUN="$(field_for_task run_accession)"
SRA_PATH="$(field_for_task sra_path)"
SRA_PATH="${SRA_PATH:-$PROJECT_ROOT/sra/$RUN/$RUN.sra}"
REMOTE_SRA_PATH="$(field_for_task remote_sra_path)"
if [[ -z "${RUN}" || -z "${SRA_PATH}" ]]; then
  echo "[ERROR] missing run_accession or sra_path for task ${TASK_ID}" >&2
  exit 2
fi

mkdir -p "$(dirname "${SRA_PATH}")" "${OUT_DIR}"
if [[ ! -s "${SRA_PATH}" ]]; then
  if [[ "${MATERIALIZE_MODE}" == "prefetch" ]]; then
    prefetch "${RUN}" --output-file "${SRA_PATH}" --max-size 200G
  elif [[ "${MATERIALIZE_MODE}" == "rclone" ]]; then
    : "${AWS_REMOTE:?set AWS_REMOTE for MATERIALIZE_MODE=rclone}"
    : "${REMOTE_SRA_PATH:?manifest must contain remote_sra_path for rclone materialization}"
    apptainer exec --bind "${PROJECT_ROOT}:${PROJECT_ROOT}" docker://rclone/rclone \
      rclone --s3-no-check-bucket copyto \
      "${AWS_REMOTE}/${REMOTE_SRA_PATH}" "${SRA_PATH}"
  else
    echo "[ERROR] unsupported MATERIALIZE_MODE=${MATERIALIZE_MODE}" >&2
    exit 2
  fi
fi

python3 "${BENCHMARK_REPO}/raw_read_preparation/sample_fixed_length_fragments_shift0_rc.py" \
  --selected-runs "${SELECTED_RUNS}" --sra-path "${SRA_PATH}" \
  --task-id "${TASK_ID}" \
  --fragment-len 4000 \
  --reads-per-run 2000 \
  --out-dir "${OUT_DIR}"

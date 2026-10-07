#!/usr/bin/env bash
#SBATCH -J pacbio4k
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 24:00:00

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-${PROJECT_ROOT}}}"
export PROJECT_ROOT
SCRIPT_DIR="${PROJECT_ROOT}/pacbio_validation/scripts"
TASK_ID="${SLURM_ARRAY_TASK_ID:?submit with --array=1-305}"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/../sampled_fragments}"

if [[ ! -f "${SCRIPT_DIR}/sample_fastq_fragments.py" ]]; then
  echo "[ERROR] sampler missing: ${SCRIPT_DIR}/sample_fastq_fragments.py" >&2
  exit 2
fi

python3 "${SCRIPT_DIR}/sample_fastq_fragments.py" \
  --task-id "${TASK_ID}" \
  --out-dir "${OUT_DIR}" \
  --seed "${SAMPLE_SEED:-20261006}" \
  --reads-per-run 2000 \
  --fragment-len 4000

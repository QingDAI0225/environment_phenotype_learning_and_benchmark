#!/usr/bin/env bash
#SBATCH --job-name=mbK2OldRep
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00

set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT

OUT_DIR=${OUT_DIR:?set OUT_DIR}
CODE_ROOT=${CODE_ROOT:?set CODE_ROOT}
SOURCE_FASTAS=${SOURCE_FASTAS:?set SOURCE_FASTAS}
MD5_MANIFEST=${MD5_MANIFEST:?set MD5_MANIFEST}
OLD_REPORT_REMOTE=${OLD_REPORT_REMOTE:?set OLD_REPORT_REMOTE}

mkdir -p "${OUT_DIR}/fastas" "${OUT_DIR}/reference_reports"
export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-${PROJECT_ROOT}/.apptainer_cache}
export APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-/tmp/${USER}-rclone-${SLURM_JOB_ID:-manual}}
mkdir -p "${APPTAINER_TMPDIR}"
apptainer exec --bind "${PROJECT_ROOT},/tmp" docker://rclone/rclone \
  rclone copy --checksum "${OLD_REPORT_REMOTE}" "${OUT_DIR}/reference_reports"

shopt -s nullglob
fastas=("${SOURCE_FASTAS}"/*.fasta)
reports=("${OUT_DIR}"/reference_reports/*.report.tsv)
if [[ ${#fastas[@]} -ne 150 || ${#reports[@]} -ne 150 ]]; then
  printf '[ERROR] expected 150 FASTAs and 150 reference reports; found %s and %s\n' \
    "${#fastas[@]}" "${#reports[@]}" >&2
  exit 1
fi
for fasta in "${fastas[@]}"; do
  target="${OUT_DIR}/fastas/$(basename "${fasta}")"
  if [[ -e ${target} && $(readlink -f "${target}") != "${fasta}" ]]; then
    printf '[ERROR] conflicting FASTA target: %s\n' "${target}" >&2
    exit 1
  fi
  [[ -e ${target} ]] || ln -s "${fasta}" "${target}"
done
python "${CODE_ROOT}/read_attention_taxonomy/audit_per_read_kraken2.py" audit-inputs \
  --md5-manifest "${MD5_MANIFEST}" --fasta-dir "${OUT_DIR}/fastas" \
  --output "${OUT_DIR}/input_audit.json"
printf '[COMPLETE] old reports restored and input FASTAs audited\n'

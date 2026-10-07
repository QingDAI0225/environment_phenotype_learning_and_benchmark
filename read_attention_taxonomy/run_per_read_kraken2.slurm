#!/usr/bin/env bash
#SBATCH --job-name=mbK2Reads
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00

set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT

ROOT="${DNA_LM_ROOT:-${PROJECT_ROOT}}"
CODE_ROOT="${METHOD_BENCHMARK_EXPORT_ROOT:-${ROOT}/git_export/metagenomic_environment_benchmark_release}"
DATA_ROOT="${METHOD_BENCHMARK_DATA_ROOT:-${ROOT}/embedding_results/method_benchmark_data_20260503}"
OUT_DIR="${OUT_DIR:-${DATA_ROOT}/analyses/core_kraken2_per_read_frag4000_shift0_v1}"
MD5_MANIFEST="${MD5_MANIFEST:-${DATA_ROOT}/formal_backup_fastas_20260710/metadata/local_file_md5_manifest.tsv}"
REFERENCE_REPORT_DIR="${REFERENCE_REPORT_DIR:-${DATA_ROOT}/recovered_taxonomy_core_20260826/reports}"
IMAGE="${KRAKEN2_IMAGE:-${ROOT}/containers/kraken2_2.1.7--pl5321h077b44d_0.sif}"
DB="${KRAKEN2_DB:-${PROJECT_ROOT}/reference/kraken2/k2_pluspfp_full_20260226}"
[[ -s "${DB}/REFERENCE_COMPLETE.json" ]] || { echo "[ERROR] missing verified full PlusPFP reference: ${DB}" >&2; exit 1; }
AUDIT="${CODE_ROOT}/read_attention_taxonomy/audit_per_read_kraken2.py"

if [[ ! -s "${OUT_DIR}/input_audit.json" ]]; then
  echo "[ERROR] missing successful input audit: ${OUT_DIR}/input_audit.json" >&2
  exit 1
fi
if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "[ERROR] this script must run as a 1-150 Slurm array" >&2
  exit 1
fi

mapfile -t CORE_ROWS < <(awk -F '\t' 'NR > 1 && $1 ~ /^core\/frag4000_by_biosample\// {print $1 "\t" $3}' "${MD5_MANIFEST}" | sort)
if [[ "${#CORE_ROWS[@]}" -ne 150 ]]; then
  echo "[ERROR] expected 150 core FASTA identities, found ${#CORE_ROWS[@]}" >&2
  exit 1
fi
row="${CORE_ROWS[$((SLURM_ARRAY_TASK_ID - 1))]}"
relative_path="${row%%$'\t'*}"
input_md5="${row##*$'\t'}"
biosample="$(basename "${relative_path}" .fasta)"
input_fasta="${OUT_DIR}/fastas/${biosample}.fasta"
classification="${OUT_DIR}/classifications/${biosample}.kraken.tsv.gz"
report="${OUT_DIR}/reports/${biosample}.report.tsv"
complete="${OUT_DIR}/complete/${biosample}.json"
reference_report="${REFERENCE_REPORT_DIR}/${biosample}.report.tsv"
image_sha256="$(sha256sum "${IMAGE}" | awk '{print $1}')"

mkdir -p "${OUT_DIR}/classifications" "${OUT_DIR}/reports" "${OUT_DIR}/complete" "${OUT_DIR}/tmp"

if python "${AUDIT}" check-sample \
  --biosample "${biosample}" --input-md5 "${input_md5}" \
  --image-sha256 "${image_sha256}" --database "${DB}" \
  --classification "${classification}" --report "${report}" --complete "${complete}" \
  >/dev/null 2>&1; then
  echo "[SKIP] valid per-read result exists: ${biosample}"
  exit 0
fi

tmp_prefix="${OUT_DIR}/tmp/${biosample}.${SLURM_JOB_ID}.${SLURM_ARRAY_TASK_ID}"
tmp_classification="${tmp_prefix}.kraken.tsv"
tmp_classification_gz="${tmp_classification}.gz"
tmp_report="${tmp_prefix}.report.tsv"
rm -f "${tmp_classification}" "${tmp_classification_gz}" "${tmp_report}"
trap 'rm -f "${tmp_classification}" "${tmp_classification_gz}" "${tmp_report}"' EXIT

# Keep numeric taxids in standard output; --use-names is intentionally omitted.
apptainer exec --bind /work "${IMAGE}" kraken2 \
  --db "${DB}" \
  --threads "${SLURM_CPUS_PER_TASK}" \
  --memory-mapping \
  --report "${tmp_report}" \
  --output "${tmp_classification}" \
  "${input_fasta}"

gzip -n -9 "${tmp_classification}"
mv "${tmp_classification_gz}" "${classification}"
mv "${tmp_report}" "${report}"

python "${AUDIT}" finalize-sample \
  --biosample "${biosample}" --input-md5 "${input_md5}" \
  --image-sha256 "${image_sha256}" --database "${DB}" \
  --classification "${classification}" --report "${report}" --complete "${complete}" \
  --reference-report "${reference_report}"

trap - EXIT
echo "[COMPLETE] ${biosample}: 2,000 per-read classifications"

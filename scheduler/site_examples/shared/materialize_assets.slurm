#!/usr/bin/env bash
#SBATCH --job-name=mbAssets
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00

set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
AWS_REMOTE="${AWS_REMOTE:?Set AWS_REMOTE for asset materialization}"

ROOT="${DNA_LM_ROOT:-${PROJECT_ROOT}}"
CODE_ROOT="${METHOD_BENCHMARK_EXPORT_ROOT:-${ROOT}/git_export/metagenomic_environment_benchmark_release}"
DATA_ROOT="${METHOD_BENCHMARK_DATA_ROOT:-${ROOT}/embedding_results/method_benchmark_data_20260503}"
ASSET_SET="${ASSET_SET:?Set ASSET_SET to core_embeddings, panel_fastas, kraken_db, or core_fastas}"
ML_ENV="${METHOD_BENCHMARK_ML_ENV:-${ROOT}/conda_envs/method_benchmark_ml_v2}"
RCLONE_IMAGE="${RCLONE_IMAGE:-docker://rclone/rclone}"

export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-${ROOT}/.apptainer_cache}"
export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-/tmp/${USER}-assets-${SLURM_JOB_ID:-manual}}"
mkdir -p "${APPTAINER_CACHEDIR}" "${APPTAINER_TMPDIR}"

materialize_core_embeddings() {
  local run_index="${RUN_INDEX:-${DATA_ROOT}/formal_backup_embeddings_20260705/metadata/core_run_index_subset.tsv}"
  local destination="${LOCAL_ROOT:-${ROOT}/embedding_results/reusable_embeddings}"
  local source="${REMOTE_ROOT:-${AWS_REMOTE}/formal_backup/method_benchmark/data/embeddings/core_outer50_l20_frag4000_20260705/core}"
  mkdir -p "${destination}"
  apptainer exec --bind "${PROJECT_ROOT}" "${RCLONE_IMAGE}" \
    rclone copy --checksum --fast-list --checkers 32 --transfers 16 \
    --filter '+ **/*shift0_blocks.20.mlp.l3.npy' --filter '- **' \
    "${source}" "${destination}"
  PYTHONPATH="${CODE_ROOT}/shared${PYTHONPATH:+:${PYTHONPATH}}" \
    "${ML_ENV}/bin/python" - "${run_index}" <<'PY'
from pathlib import Path
import sys
from method_benchmark_common import load_core_rows, shift0_files

rows = load_core_rows(Path(sys.argv[1]))
bad = [
    (row["run_accession"], len(shift0_files(Path(row["embedding_path_l20_frag4000"]), "L20")))
    for row in rows
]
bad = [item for item in bad if item[1] != 2000]
if len(rows) != 150 or bad:
    raise RuntimeError(f"Core embedding audit failed: samples={len(rows)} bad={bad[:20]}")
print("[OK] verified 150 core samples x 2,000 shift0 L20/4kb embeddings")
PY
  find "${destination}" -type f -name '*shift0_blocks.20.mlp.l3.npy' -exec touch {} +
}

materialize_panel_fastas() {
  : "${FASTA_DIR:?Set FASTA_DIR}"
  : "${PANEL_METADATA:?Set PANEL_METADATA}"
  : "${REMOTE_FASTA_DIR:?Set REMOTE_FASTA_DIR}"
  mkdir -p "${FASTA_DIR}"
  apptainer exec --bind /work,/cwork "${RCLONE_IMAGE}" \
    rclone copy --checksum --fast-list --checkers 8 --transfers 4 \
    "${REMOTE_FASTA_DIR}" "${FASTA_DIR}"
  local missing=0
  while IFS=$'\t' read -r run_accession; do
    local path="${FASTA_DIR}/${run_accession}.fragments.fasta"
    if [[ ! -s "${path}" ]]; then
      echo "[ERROR] missing panel FASTA: ${path}" >&2
      missing=$((missing + 1))
    fi
  done < <(awk -F '\t' 'NR==1 {for(i=1;i<=NF;i++) if($i=="run_accession") c=i; next} {print $c}' "${PANEL_METADATA}")
  [[ "${missing}" -eq 0 ]] || exit 1
  find "${FASTA_DIR}" -type f -exec touch {} +
  touch "${FASTA_DIR}/MATERIALIZATION_COMPLETE"
}

materialize_kraken_db() {
  : "${KRAKEN_DB_ROOT:?Set KRAKEN_DB_ROOT}"
  local url="${DB_ARCHIVE_URL:-https://genome-idx.s3.amazonaws.com/kraken/k2_pluspfp_16gb_20240112.tar.gz}"
  local expected_sha="${DB_ARCHIVE_SHA256:-24f5f7d37675a90b54a840a5ee6e0b052dfe18b83d73d2d8f28c61811c9dad81}"
  local parent archive lock db_dir staging observed
  parent="$(dirname "${KRAKEN_DB_ROOT}")"
  archive="${parent}/k2_pluspfp_16gb_20240112.tar.gz"
  lock="${parent}/k2_pluspfp_16gb_20240112.materialize.lock"
  mkdir -p "${parent}"
  exec 9>"${lock}"
  flock 9
  db_dir="$(find "${KRAKEN_DB_ROOT}" -maxdepth 3 -type f -name hash.k2d -printf '%h\n' 2>/dev/null | head -n1 || true)"
  if [[ -n "${db_dir}" && -s "${db_dir}/taxo.k2d" && -s "${db_dir}/opts.k2d" ]]; then
    find "${KRAKEN_DB_ROOT}" -exec touch {} +
    echo "[READY] existing Kraken2 database: ${db_dir}"
    return
  fi
  if [[ -s "${archive}" ]]; then
    observed="$(sha256sum "${archive}" | awk '{print $1}')"
    [[ "${observed}" == "${expected_sha}" ]] || mv "${archive}" "${archive}.invalid_sha256.${SLURM_JOB_ID:-manual}"
  fi
  if [[ ! -s "${archive}" ]]; then
    curl --fail --location --retry 8 --retry-delay 15 --continue-at - \
      --output "${archive}.partial" "${url}"
    mv "${archive}.partial" "${archive}"
  fi
  echo "${expected_sha}  ${archive}" | sha256sum --check --status
  staging="${KRAKEN_DB_ROOT}.staging.${SLURM_JOB_ID:-manual}"
  [[ ! -e "${staging}" ]] || { echo "[ERROR] staging path exists: ${staging}" >&2; exit 1; }
  mkdir -p "${staging}"
  tar -xzf "${archive}" -C "${staging}"
  db_dir="$(find "${staging}" -maxdepth 3 -type f -name hash.k2d -printf '%h\n' | head -n1)"
  [[ -n "${db_dir}" && -s "${db_dir}/taxo.k2d" && -s "${db_dir}/opts.k2d" ]] || {
    echo "[ERROR] archive does not contain a complete Kraken2 database" >&2
    exit 1
  }
  if [[ -e "${KRAKEN_DB_ROOT}" ]]; then
    mv "${KRAKEN_DB_ROOT}" "${KRAKEN_DB_ROOT}.invalid.${SLURM_JOB_ID:-manual}"
  fi
  mv "${staging}" "${KRAKEN_DB_ROOT}"
  find "${KRAKEN_DB_ROOT}" -exec touch {} +
  touch "${archive}"
}

materialize_core_fastas() {
  local out_dir="${OUT_DIR:-${DATA_ROOT}/analyses/core_kraken2_per_read_frag4000_shift0_v1}"
  local source="${CORE_FASTA_REMOTE_ROOT:-${AWS_REMOTE}/formal_backup/method_benchmark/data/fasta/core_outer50_subsampling_core_20260710/core/frag4000_by_biosample}"
  local manifest="${MD5_MANIFEST:-${DATA_ROOT}/formal_backup_fastas_20260710/metadata/local_file_md5_manifest.tsv}"
  mkdir -p "${out_dir}/fastas" "${out_dir}/logs"
  apptainer exec --bind "${PROJECT_ROOT}" "${RCLONE_IMAGE}" \
    rclone copy --checksum --fast-list --checkers 16 --transfers 8 \
    "${source}" "${out_dir}/fastas"
  "${ML_ENV}/bin/python" "${CODE_ROOT}/read_attention_taxonomy/audit_per_read_kraken2.py" audit-inputs \
    --md5-manifest "${manifest}" --fasta-dir "${out_dir}/fastas" \
    --output "${out_dir}/input_audit.json"
  find "${out_dir}/fastas" -maxdepth 1 -type f -name '*.fasta' -exec touch {} +
}

case "${ASSET_SET}" in
  core_embeddings) materialize_core_embeddings ;;
  panel_fastas) materialize_panel_fastas ;;
  kraken_db) materialize_kraken_db ;;
  core_fastas) materialize_core_fastas ;;
  *) echo "[ERROR] unsupported ASSET_SET=${ASSET_SET}" >&2; exit 2 ;;
esac

echo "[COMPLETE] materialized and audited asset set: ${ASSET_SET}"

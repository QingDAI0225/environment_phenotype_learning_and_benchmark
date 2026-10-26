#!/usr/bin/env bash
#SBATCH --job-name=mbK2FullRead
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00

set -euo pipefail

DB_ROOT=${DB_ROOT:?set DB_ROOT}
OUT_DIR=${OUT_DIR:?set OUT_DIR}
CODE_ROOT=${CODE_ROOT:?set CODE_ROOT}
[[ -f ${DB_ROOT}/REFERENCE_COMPLETE.json ]] || {
  printf '[ERROR] full PlusPFP reference is not verified: %s\n' "${DB_ROOT}" >&2
  exit 1
}
export KRAKEN2_DB=${DB_ROOT}
export REFERENCE_REPORT_DIR=${OUT_DIR}/reference_reports
export METHOD_BENCHMARK_EXPORT_ROOT=${CODE_ROOT}
exec bash "${CODE_ROOT}/read_attention_taxonomy/run_per_read_kraken2.slurm"

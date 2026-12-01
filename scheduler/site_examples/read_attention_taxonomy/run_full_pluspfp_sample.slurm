#!/usr/bin/env bash
#SBATCH --job-name=mbK2FullRead
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00

set -euo pipefail

DB_ROOT=${DB_ROOT:?set DB_ROOT}
OUT_DIR=${OUT_DIR:?set OUT_DIR}
[[ -f ${DB_ROOT}/REFERENCE_COMPLETE.json ]] || {
  printf '[ERROR] full PlusPFP reference is not verified: %s\n' "${DB_ROOT}" >&2
  exit 1
}
export KRAKEN2_DB=${DB_ROOT}
exec bash "${BENCHMARK_REPO}/scheduler/site_examples/read_attention_taxonomy/run_per_read_kraken2.slurm"

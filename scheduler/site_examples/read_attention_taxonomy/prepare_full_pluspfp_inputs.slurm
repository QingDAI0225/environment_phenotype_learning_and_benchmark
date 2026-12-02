#!/usr/bin/env bash
#SBATCH --job-name=ontKrakenInputs
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00

set -euo pipefail
python "${BENCHMARK_REPO}/read_attention_taxonomy/audit_per_read_kraken2.py" audit-inputs \
  --md5-manifest "${MD5_MANIFEST}" --fasta-dir "${SOURCE_FASTAS}" --output "${OUT_DIR}/input_audit.json"

#!/usr/bin/env bash
#SBATCH --job-name=mbK2Audit
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00

set -euo pipefail
BENCHMARK_REPO="${BENCHMARK_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT

ROOT="${DNA_LM_ROOT:-${PROJECT_ROOT}}"
CODE_ROOT="${METHOD_BENCHMARK_EXPORT_ROOT:-${BENCHMARK_REPO}}"
DATA_ROOT="${METHOD_BENCHMARK_DATA_ROOT:-${ROOT}/embedding_results/method_benchmark_data_20260503}"
OUT_DIR="${OUT_DIR:-${DATA_ROOT}/analyses/ont_kraken2}"
MD5_MANIFEST="${MD5_MANIFEST:-${BENCHMARK_REPO}/metadata/core_fasta_md5.tsv}"
python "${CODE_ROOT}/read_attention_taxonomy/audit_per_read_kraken2.py" audit-outputs \
  --md5-manifest "${MD5_MANIFEST}" \
  --out-dir "${OUT_DIR}"

#!/usr/bin/env bash
#SBATCH --job-name=mbK2Audit
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00

set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT

ROOT="${DNA_LM_ROOT:-${PROJECT_ROOT}}"
CODE_ROOT="${METHOD_BENCHMARK_EXPORT_ROOT:-${ROOT}/git_export/metagenomic_environment_benchmark_release}"
DATA_ROOT="${METHOD_BENCHMARK_DATA_ROOT:-${ROOT}/embedding_results/method_benchmark_data_20260503}"
OUT_DIR="${OUT_DIR:-${DATA_ROOT}/analyses/core_kraken2_per_read_frag4000_shift0_v1}"
MD5_MANIFEST="${MD5_MANIFEST:-${DATA_ROOT}/formal_backup_fastas_20260710/metadata/local_file_md5_manifest.tsv}"
ATTENTION="${ATTENTION:-${DATA_ROOT}/analyses/environment_attention_optuna_expanded56_v2/embedding_outertest_full_read_attention_10seed/all_outertest_read_attention_10seed_mean.tsv.gz}"

python "${CODE_ROOT}/read_attention_taxonomy/audit_per_read_kraken2.py" audit-outputs \
  --md5-manifest "${MD5_MANIFEST}" \
  --out-dir "${OUT_DIR}" \
  --attention "${ATTENTION}"

#!/usr/bin/env bash
#SBATCH --job-name=ontK2full
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00

set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
TAX="${ROOT}/embedding_results/method_benchmark_data_20260503/analyses/challenging_panel_current_v1/taxonomy"
MANIFEST="${TAX}/kraken2_frag4000_biosample_manifest.tsv"
IMAGE="${ROOT}/containers/kraken2_2.1.7--pl5321h077b44d_0.sif"
DB="${ROOT}/reference/kraken2/k2_pluspfp_full_20260226"
TASK="${SLURM_ARRAY_TASK_ID:?run as 1-50 array}"
[[ -s "${DB}/REFERENCE_COMPLETE.json" && -s "${TAX}/INPUTS.json" ]]

python - "${MANIFEST}" "${TASK}" <<'PY' >"${TAX}/tmp_row_${TASK}.sh"
import csv,shlex,sys
rows=list(csv.DictReader(open(sys.argv[1]),delimiter='\t'))
r=rows[int(sys.argv[2])-1]
for k in ('biosample_accession','input_fasta','input_fasta_sha256','report_path','classification_path'):
 print(f'{k}={shlex.quote(r[k])}')
PY
source "${TAX}/tmp_row_${TASK}.sh"
rm "${TAX}/tmp_row_${TASK}.sh"
COMPLETE="${TAX}/complete/${biosample_accession}.json"
if [[ -s "${COMPLETE}" && -s "${report_path}" && -s "${classification_path}" ]]; then
  echo "[SKIP] ${biosample_accession}"; exit 0
fi
[[ "$(sha256sum "${input_fasta}" | cut -d' ' -f1)" == "${input_fasta_sha256}" ]]
TMP="${TAX}/tmp/${biosample_accession}.${SLURM_JOB_ID}.${TASK}"
mkdir -p "${TAX}/tmp"
trap 'rm -f "${TMP}.tsv" "${TMP}.tsv.gz" "${TMP}.report"' EXIT
apptainer exec --bind /work "${IMAGE}" kraken2 \
  --db "${DB}" --threads "${SLURM_CPUS_PER_TASK}" --memory-mapping \
  --report "${TMP}.report" --output "${TMP}.tsv" "${input_fasta}"
[[ "$(wc -l <"${TMP}.tsv")" -eq 2000 ]]
gzip -n -9 "${TMP}.tsv"
mv "${TMP}.tsv.gz" "${classification_path}"
mv "${TMP}.report" "${report_path}"
python - "${COMPLETE}" "${input_fasta_sha256}" "${classification_path}" "${report_path}" <<'PY'
import hashlib,json,sys
from pathlib import Path
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
out,input_sha,classification,report=sys.argv[1:]
Path(out).write_text(json.dumps({'input_fasta_sha256':input_sha,'classification_sha256':sha(classification),'report_sha256':sha(report),'n_reads':2000,'reference':'k2_pluspfp_20260226 full','kraken2_version':'2.17.1'},indent=2,sort_keys=True)+'\n')
PY
trap - EXIT
echo "[COMPLETE] ${biosample_accession}"

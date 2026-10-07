#!/usr/bin/env bash
#SBATCH --job-name=pacbioK2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/kraken2_%A_%a.out
#SBATCH --error=slurm_logs/kraken2_%A_%a.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
OUT="${ROOT}/pacbio_validation/external_test"
DB="${ROOT}/reference/kraken2/k2_pluspfp_full_20260226"
IMAGE="${ROOT}/containers/kraken2_2.1.7--pl5321h077b44d_0.sif"
TASK="${SLURM_ARRAY_TASK_ID:?submit as 1-148 array}"
eval "$(python3 - "${OUT}/taxonomy/kraken2_frag4000_biosample_manifest.tsv" "${TASK}" <<'PY'
import csv,shlex,sys
rows=list(csv.DictReader(open(sys.argv[1]),delimiter='\t'))
row=rows[int(sys.argv[2])-1]
assert int(row['task_id'])==int(sys.argv[2])
for key in ('biosample_accession','input_fasta','input_fasta_sha256','report_path','classification_path'):
 print(f'{key}={shlex.quote(row[key])}')
PY
)"
DONE="${OUT}/taxonomy/complete/${biosample_accession}.json"
if [[ -s "$DONE" && -s "$report_path" && -s "$classification_path" ]]; then echo "[SKIP] $biosample_accession"; exit 0; fi
[[ "$(sha256sum "$input_fasta" | cut -d' ' -f1)" == "$input_fasta_sha256" ]]
TMP="${OUT}/taxonomy/tmp/${biosample_accession}.${SLURM_JOB_ID}.${TASK}"
trap 'rm -f "${TMP}.tsv" "${TMP}.tsv.gz" "${TMP}.report"' EXIT
apptainer exec --bind /work "$IMAGE" kraken2 --db "$DB" --threads "${SLURM_CPUS_PER_TASK}" \
  --memory-mapping --report "${TMP}.report" --output "${TMP}.tsv" "$input_fasta"
[[ "$(wc -l <"${TMP}.tsv")" -eq 2000 ]]
gzip -n -9 "${TMP}.tsv"
mv "${TMP}.tsv.gz" "$classification_path"
mv "${TMP}.report" "$report_path"
python3 - "$DONE" "$input_fasta_sha256" "$classification_path" "$report_path" <<'PY'
import hashlib,json,sys
from pathlib import Path
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
out,source,classification,report=sys.argv[1:]
Path(out).write_text(json.dumps({'input_fasta_sha256':source,'classification_sha256':sha(classification),
 'report_sha256':sha(report),'n_reads':2000,'reference':'k2_pluspfp_20260226 full',
 'kraken2_version':'2.17.1'},indent=2,sort_keys=True)+'\n')
PY
trap - EXIT
echo "[COMPLETE] $biosample_accession"

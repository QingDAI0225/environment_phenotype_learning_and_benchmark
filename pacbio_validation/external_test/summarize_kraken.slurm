#!/usr/bin/env bash
#SBATCH --job-name=pacbioK2sum
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/kraken_summary_%j.out
#SBATCH --error=slurm_logs/kraken_summary_%j.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
OUT="$ROOT/pacbio_validation/external_test"
[[ "$(find "$OUT/taxonomy/complete" -maxdepth 1 -name '*.json' | wc -l)" -eq 148 ]]
python3 - "$OUT" <<'PY'
import csv,hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]);rows=list(csv.DictReader((root/'taxonomy/kraken2_frag4000_biosample_manifest.tsv').open(),delimiter='\t'))
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
for row in rows:
 sample=row['biosample_accession'];done=json.loads((root/'taxonomy/complete'/f'{sample}.json').read_text())
 assert done['input_fasta_sha256']==row['input_fasta_sha256']
 for key,path in [('report',Path(row['report_path'])),('classification',Path(row['classification_path']))]:
  assert sha(path)==done[f'{key}_sha256'],path
print('Verified',len(rows),'per-read Kraken2 outputs')
PY
KRAKEN2_ANALYSIS_ROOT="$OUT/taxonomy" python3 "$ROOT/git_export/metagenomic_environment_benchmark_release/taxonomy/taxonomy/summarize_kraken2_reports.py"
PYTHONPATH="$ROOT/git_export/metagenomic_environment_benchmark_release/challenging_panel" python3 \
  "$ROOT/git_export/metagenomic_environment_benchmark_release/challenging_panel/convert_abmil_rank_reports.py" \
  --source-reports "$OUT/taxonomy/reports" \
  --panel-metadata "$OUT/taxonomy/kraken2_frag4000_biosample_manifest.tsv" \
  --out-dir "$OUT/abmil_reports"

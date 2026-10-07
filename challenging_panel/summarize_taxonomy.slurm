#!/usr/bin/env bash
#SBATCH --job-name=ontK2summary
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
TAX="${ROOT}/embedding_results/method_benchmark_data_20260503/analyses/challenging_panel_current_v1/taxonomy"
[[ "$(find "${TAX}/complete" -maxdepth 1 -name '*.json' | wc -l)" -eq 50 ]]
for item in "${TAX}/complete"/*.json; do
  python - "${item}" <<'PY'
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1]);d=json.load(p.open())
assert d['n_reads']==2000 and d['reference']=='k2_pluspfp_20260226 full'
sample=p.stem;root=p.parents[1]
for name,path in [('report',root/'reports'/f'{sample}.report.tsv'),
                  ('classification',root/'classifications'/f'{sample}.kraken.tsv.gz')]:
 h=hashlib.sha256()
 with path.open('rb') as handle:
  for chunk in iter(lambda:handle.read(8*1024*1024),b''):h.update(chunk)
 assert h.hexdigest()==d[f'{name}_sha256'],path
PY
done
KRAKEN2_ANALYSIS_ROOT="${TAX}" python "${ROOT}/git_export/metagenomic_environment_benchmark_release/taxonomy/taxonomy/summarize_kraken2_reports.py"
[[ -s "${TAX}/summaries/species_level_long.tsv" ]]
echo '[COMPLETE] 50 full PlusPFP panel taxonomy summaries'

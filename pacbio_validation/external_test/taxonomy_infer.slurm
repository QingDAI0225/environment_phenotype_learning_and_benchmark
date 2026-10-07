#!/usr/bin/env bash
#SBATCH --job-name=pacbioTaxInfer
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/taxonomy_infer_%A_%a.out
#SBATCH --error=slurm_logs/taxonomy_infer_%A_%a.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
CODE="$ROOT/git_export/metagenomic_environment_benchmark_release"
OLD="$ROOT/embedding_results/method_benchmark_data_20260503/analyses/challenging_panel_current_v1"
OUT="$ROOT/pacbio_validation/external_test"
METHOD="${METHOD:?xgb_family or enet_species}"
[[ "$METHOD" == xgb_family || "$METHOD" == enet_species ]]
TASK="${SLURM_ARRAY_TASK_ID:?run 1-18 array}"
FOLD=$(( (TASK-1)/3+1 ))
SEED=$(( (TASK-1)%3+1 ))
MEMBER=$(printf 'member_fold%02d_seed%02d' "$FOLD" "$SEED")
SOURCE="$OLD/$METHOD/members/$MEMBER"
TARGET="$OUT/$METHOD/members/$MEMBER"
mkdir -p "$TARGET"
[[ -s "$SOURCE/COMPLETE.json" && -s "$SOURCE/model/model.pkl" ]]
"$ROOT/conda_envs/method_benchmark_ml_v2/bin/python" - "$SOURCE" <<'PY'
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1]);d=json.loads((p/'COMPLETE.json').read_text())
assert hashlib.sha256((p/'model/model.pkl').read_bytes()).hexdigest()==d['model_sha256']
PY
export PYTHONPATH="$CODE/taxonomy/shared:${PYTHONPATH:-}"
"$ROOT/conda_envs/method_benchmark_ml_v2/bin/python" "$CODE/challenging_panel/run_fullcore_outer50.py" \
  --outer-layout "$OUT/taxonomy/kraken2_frag4000_biosample_manifest.tsv" \
  --outer-summary-root "$OUT/taxonomy/summaries" \
  --model-path "$SOURCE/model/model.pkl" --out-dir "$TARGET"
python3 - "$TARGET" "$SOURCE" <<'PY'
import hashlib,json,sys
from pathlib import Path
target,source=map(Path,sys.argv[1:])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
(target/'COMPLETE.json').write_text(json.dumps({'n_panel':148,'source_model_sha256':sha(source/'model/model.pkl'),
 'predictions_sha256':sha(target/'predictions.tsv')},indent=2,sort_keys=True)+'\n')
PY

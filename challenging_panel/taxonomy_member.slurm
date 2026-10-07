#!/usr/bin/env bash
#SBATCH --job-name=ontTaxFinal
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
CODE="${ROOT}/git_export/metagenomic_environment_benchmark_release"
DATA="${ROOT}/embedding_results/method_benchmark_data_20260503"
OUT="${DATA}/analyses/challenging_panel_current_v1"
METHOD="${METHOD:?method is xgb or enet}"
RANK="${RANK:?rank is family, genus or species}"
TASK="${SLURM_ARRAY_TASK_ID:?run as array}"
MANIFEST="${OUT}/inputs/${METHOD}_${RANK}_members.tsv"
readarray -t FIELDS < <(python - "${MANIFEST}" "${TASK}" <<'PY'
import csv,sys
rows=list(csv.DictReader(open(sys.argv[1]),delimiter='\t'))
r=rows[int(sys.argv[2])-1]
assert int(r['task_id'])==int(sys.argv[2])
for key in ('member_id','seed','config_path','config_sha256'):print(r[key])
PY
)
MEMBER="${OUT}/${METHOD}_${RANK}/members/member_${FIELDS[0]}"
CONFIG="${FIELDS[2]}"
[[ "$(sha256sum "${CONFIG}" | cut -d' ' -f1)" == "${FIELDS[3]}" ]]
if [[ -s "${MEMBER}/COMPLETE.json" ]]; then echo "[SKIP] ${MEMBER}"; exit 0; fi
mkdir -p "${MEMBER}/model" "${MEMBER}/prediction"
MODEL=xgboost; [[ "${METHOD}" == enet ]] && MODEL=elastic_net
PY="${ROOT}/conda_envs/method_benchmark_ml_v2/bin/python"
export PYTHONPATH="${CODE}/taxonomy/shared:${PYTHONPATH:-}"
"${PY}" "${CODE}/challenging_panel/run_fullcore_final_train.py" \
  --run-index "${DATA}/formal_backup_embeddings_20260705/metadata/core_run_index_subset.tsv" \
  --summary-root "${DATA}/analyses/taxonomy_pinned_kraken_reproduction_v1/summaries" \
  --selected-trial "${CONFIG}" --out-dir "${MEMBER}/model" \
  --model-type "${MODEL}" --rank-level "${RANK}" --seed "${FIELDS[1]}" --max-iter 20000
"${PY}" "${CODE}/challenging_panel/run_fullcore_outer50.py" \
  --outer-layout "${CODE}/metadata/outer_panel_samples.tsv" \
  --outer-summary-root "${OUT}/taxonomy/summaries" \
  --model-path "${MEMBER}/model/model.pkl" --out-dir "${MEMBER}/prediction"
cp "${MEMBER}/prediction/predictions.tsv" "${MEMBER}/predictions.tsv"
"${PY}" - "${MEMBER}" "${CONFIG}" <<'PY'
import hashlib,json,pickle,sys
from pathlib import Path
import numpy as np
member,selected=map(Path,sys.argv[1:])
with (member/'model/model.pkl').open('rb') as h:model=pickle.load(h)['model']
if hasattr(model,'n_iter_') and int(np.max(model.n_iter_))>=int(model.max_iter):
 raise RuntimeError('Elastic net full-core fit did not converge')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
(member/'COMPLETE.json').write_text(json.dumps({'config_sha256':sha(selected),'model_sha256':sha(member/'model/model.pkl'),'predictions_sha256':sha(member/'predictions.tsv'),'n_core':150,'n_panel':50,'max_n_iter':int(np.max(model.n_iter_)) if hasattr(model,'n_iter_') else None},indent=2,sort_keys=True)+'\n')
PY

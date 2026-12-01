#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCHMARK_REPO="${BENCHMARK_REPO:-$(cd "${HERE}/../../../../.." && pwd)}"
export BENCHMARK_REPO
ROOT="${BENCHMARK_REPO}/evo2_abmil/reference_source"
source "${BENCHMARK_REPO}/scheduler/site_examples/shared/path_config.sh"

MODALITY="${MODALITY:?Set MODALITY=embedding or taxonomy}"
OUT_DIR="${OUT_DIR:?Set OUT_DIR}"
OUTER_FOLD="${OUTER_FOLD:?Set OUTER_FOLD=1..6}"
ACCOUNT="${ACCOUNT:?Set Slurm account}"
PARTITION="${PARTITION:?Set Slurm partition}"
CONTROLLER_PARTITION="${CONTROLLER_PARTITION:?Set controller partition}"
ARRAY_THROTTLE="${ARRAY_THROTTLE:-8}"
MEMORY="${MEMORY:-64G}"
TIME_LIMIT="${TIME_LIMIT:-1-00:00:00}"
PRIMARY_SEED="${PRIMARY_SEED:-1729}"
SAMPLER_SEED="${SAMPLER_SEED:-271828}"
METADATA="${METADATA:-${ROOT}/metadata/core_samples.tsv}"
SPLIT_MANIFEST="${SPLIT_MANIFEST:-${ROOT}/metadata/core_project_nested_splits.tsv}"
RUN_INDEX="${RUN_INDEX:-${BENCHMARK_REPO}/metadata/core_run_index_subset.tsv}"
REPORTS_DIR="${REPORTS_DIR:-${PROJECT_ROOT}/embedding_results/method_benchmark_data_20260503/analyses/ont_kraken2/reports}"
SHARED_ASSET_MANIFEST="${SHARED_ASSET_MANIFEST:-$(dirname "${OUT_DIR}")/embedding_asset_manifest.tsv}"

ENV_PATH="${ENV_PATH:-$(bash "${BENCHMARK_REPO}/scheduler/site_examples/shared/resolve_method_benchmark_env.sh" attention_optuna)}"
PY="${ENV_PATH}/bin/python"

env -u PYTHONPATH PYTHONNOUSERSITE=1 \
  "${PY}" "${ROOT}/environment_attention_optuna/check_runtime.py"

if [[ ! -f "${OUT_DIR}/run_manifest.json" ]]; then
  BOOTSTRAP_LOG_DIR="${OUT_DIR}.bootstrap_logs"
  BOOTSTRAP_RECORD="${OUT_DIR}.bootstrap_jobs.tsv"
  mkdir -p "$BOOTSTRAP_LOG_DIR"
  if [[ -f "$BOOTSTRAP_RECORD" ]]; then
    echo "[WAIT] initialization already submitted; inspect $BOOTSTRAP_RECORD"
    exit 0
  fi
  INIT_EXPORTS="ALL,METHOD_BENCHMARK_EXPORT_ROOT=${ROOT},ENV_PATH=${ENV_PATH},OUT_DIR=${OUT_DIR},MODALITY=${MODALITY},OUTER_FOLD=${OUTER_FOLD},METADATA=${METADATA},SPLIT_MANIFEST=${SPLIT_MANIFEST},RUN_INDEX=${RUN_INDEX},REPORTS_DIR=${REPORTS_DIR},SHARED_ASSET_MANIFEST=${SHARED_ASSET_MANIFEST},PRIMARY_SEED=${PRIMARY_SEED},SAMPLER_SEED=${SAMPLER_SEED}"
  INIT_ID="$(sbatch --parsable -A "${ACCOUNT}" -p "${CONTROLLER_PARTITION}" \
    -J envAttInit -N 1 -n 1 -c 4 --mem=16G -t 08:00:00 \
    --export="$INIT_EXPORTS" \
    -o "${BOOTSTRAP_LOG_DIR}/init_%j.out" -e "${BOOTSTRAP_LOG_DIR}/init_%j.err" \
    "${HERE}/init.slurm")"
  INIT_ID="${INIT_ID%%;*}"
  CTL_ID="$(sbatch --parsable -A "${ACCOUNT}" -p "${CONTROLLER_PARTITION}" \
    -J envAttCtl -N 1 -n 1 -c 1 --mem=4G -t 02:00:00 \
    --dependency="afterok:${INIT_ID}" \
    -o "${BOOTSTRAP_LOG_DIR}/controller_%j.out" -e "${BOOTSTRAP_LOG_DIR}/controller_%j.err" \
    --wrap "MODALITY='${MODALITY}' OUT_DIR='${OUT_DIR}' OUTER_FOLD='${OUTER_FOLD}' ACCOUNT='${ACCOUNT}' PARTITION='${PARTITION}' CONTROLLER_PARTITION='${CONTROLLER_PARTITION}' ARRAY_THROTTLE='${ARRAY_THROTTLE}' MEMORY='${MEMORY}' TIME_LIMIT='${TIME_LIMIT}' METADATA='${METADATA}' SPLIT_MANIFEST='${SPLIT_MANIFEST}' RUN_INDEX='${RUN_INDEX}' REPORTS_DIR='${REPORTS_DIR}' PRIMARY_SEED='${PRIMARY_SEED}' SAMPLER_SEED='${SAMPLER_SEED}' CONDA_OFFLINE=1 bash '${HERE}/submit.sh'")"
  CTL_ID="${CTL_ID%%;*}"
  printf 'stage\tjob_id\ninit\t%s\ncontroller\t%s\n' "$INIT_ID" "$CTL_ID" > "$BOOTSTRAP_RECORD"
  printf 'stage=initialization job_id=%s controller_job_id=%s\n' "$INIT_ID" "$CTL_ID"
  exit 0
fi

mkdir -p "${OUT_DIR}/logs"

if [[ -f "${OUT_DIR}/COMPLETE.json" ]]; then
  env -u PYTHONPATH PYTHONNOUSERSITE=1 "${PY}" "${ROOT}/environment_attention_optuna/workflow.py" \
    aggregate-final --out-dir "${OUT_DIR}" >/dev/null
  echo "[COMPLETE] ${OUT_DIR}"
  exit 0
fi

submit_array() {
  local manifest="$1"
  local name="$2"
  local count
  count="$(( $(wc -l < "${manifest}") - 1 ))"
  sbatch --parsable "${SCHED_ARGS[@]}" \
    -J "${name}" --array="1-${count}%${ARRAY_THROTTLE}" \
    --gres=gpu:1 -N 1 -n 1 -c 8 --mem="${MEMORY}" -t "${TIME_LIMIT}" \
    --export=ALL,METHOD_BENCHMARK_EXPORT_ROOT="${ROOT}",RUN_DIR="${OUT_DIR}",TASK_MANIFEST="${manifest}",ENV_PATH="${ENV_PATH}" \
    -o "${OUT_DIR}/logs/${name}_%A_%a.out" \
    -e "${OUT_DIR}/logs/${name}_%A_%a.err" \
    "${HERE}/run_array.slurm"
}

submit_controller() {
  local dependency="$1"
  local command="$2"
  sbatch --parsable -A "${ACCOUNT}" -p "${CONTROLLER_PARTITION}" \
    -J envAttCtl -N 1 -n 1 -c 1 --mem=4G -t 02:00:00 \
    --dependency="afterok:${dependency}" \
    -o "${OUT_DIR}/logs/controller_%j.out" \
    -e "${OUT_DIR}/logs/controller_%j.err" \
    --wrap "set -euo pipefail; export LD_LIBRARY_PATH='${ENV_PATH}/lib':\${LD_LIBRARY_PATH:-}; export PYTHONNOUSERSITE=1; unset PYTHONPATH; '${PY}' '${ROOT}/environment_attention_optuna/workflow.py' ${command} --out-dir '${OUT_DIR}'; MODALITY='${MODALITY}' OUT_DIR='${OUT_DIR}' OUTER_FOLD='${OUTER_FOLD}' ACCOUNT='${ACCOUNT}' PARTITION='${PARTITION}' CONTROLLER_PARTITION='${CONTROLLER_PARTITION}' ARRAY_THROTTLE='${ARRAY_THROTTLE}' MEMORY='${MEMORY}' TIME_LIMIT='${TIME_LIMIT}' METADATA='${METADATA}' SPLIT_MANIFEST='${SPLIT_MANIFEST}' RUN_INDEX='${RUN_INDEX}' REPORTS_DIR='${REPORTS_DIR}' bash '${HERE}/submit.sh'"
}

if [[ -f "${OUT_DIR}/final_refit_manifest.tsv" ]]; then
  JOB_ID="$(submit_array "${OUT_DIR}/final_refit_manifest.tsv" envAttFinal)"
  AGG_ID="$(sbatch --parsable -A "${ACCOUNT}" -p "${CONTROLLER_PARTITION}" \
    -J envAttAgg -N 1 -n 1 -c 1 --mem=4G -t 02:00:00 \
    --dependency="afterok:${JOB_ID}" \
    -o "${OUT_DIR}/logs/final_aggregate_%j.out" \
    -e "${OUT_DIR}/logs/final_aggregate_%j.err" \
    --wrap "export LD_LIBRARY_PATH='${ENV_PATH}/lib':\${LD_LIBRARY_PATH:-}; export PYTHONNOUSERSITE=1; unset PYTHONPATH; '${PY}' '${ROOT}/environment_attention_optuna/workflow.py' aggregate-final --out-dir '${OUT_DIR}'")"
  printf 'stage=final job_id=%s aggregate_job_id=%s\n' "${JOB_ID}" "${AGG_ID}"
  exit 0
fi

if [[ -f "${OUT_DIR}/replication_manifest.tsv" ]]; then
  JOB_ID="$(submit_array "${OUT_DIR}/replication_manifest.tsv" envAttRep)"
  CTL_ID="$(submit_controller "${JOB_ID}" aggregate-replication)"
  printf 'stage=replication job_id=%s controller_job_id=%s\n' "${JOB_ID}" "${CTL_ID}"
  exit 0
fi

TASK_MANIFEST="$(env -u PYTHONPATH PYTHONNOUSERSITE=1 "${PY}" "${ROOT}/environment_attention_optuna/workflow.py" plan --out-dir "${OUT_DIR}" | tail -n 1)"
JOB_ID="$(submit_array "${TASK_MANIFEST}" envAttWave)"
CTL_ID="$(submit_controller "${JOB_ID}" finalize-wave)"
printf 'stage=optuna manifest=%s job_id=%s controller_job_id=%s\n' \
  "${TASK_MANIFEST}" "${JOB_ID}" "${CTL_ID}"

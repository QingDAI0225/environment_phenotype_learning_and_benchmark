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
ACCOUNT="${ACCOUNT:-}"
PARTITION="${PARTITION:-}"
while getopts 'A:p:' option; do
  case "$option" in
    A) ACCOUNT="$OPTARG" ;;
    p) PARTITION="$OPTARG" ;;
    *) exit 2 ;;
  esac
done
shift "$((OPTIND - 1))"
if (( $# )); then
  printf 'Unexpected argument: %s\n' "$1" >&2
  exit 2
fi
CONTROLLER_PARTITION="${CONTROLLER_PARTITION:-${PARTITION}}"
ARRAY_THROTTLE="${ARRAY_THROTTLE:-8}"
MEMORY="${MEMORY:-64G}"
TIME_LIMIT="${TIME_LIMIT:-1-00:00:00}"
PRIMARY_SEED="${PRIMARY_SEED:-1729}"
SAMPLER_SEED="${SAMPLER_SEED:-271828}"
METADATA="${METADATA:-${BENCHMARK_REPO}/metadata/core_samples.tsv}"
SPLIT_MANIFEST="${SPLIT_MANIFEST:-${ROOT}/metadata/core_project_nested_splits.tsv}"
RUN_INDEX="${RUN_INDEX:-${BENCHMARK_REPO}/metadata/core_run_index_subset.tsv}"
REPORTS_DIR="${REPORTS_DIR:-${PROJECT_ROOT}/embedding_results/method_benchmark_data_20260503/analyses/ont_kraken2/reports}"
SHARED_ASSET_MANIFEST="${SHARED_ASSET_MANIFEST:-$(dirname "${OUT_DIR}")/embedding_asset_manifest.tsv}"

ENV_PATH="${ENV_PATH:-$(bash "${BENCHMARK_REPO}/scheduler/site_examples/shared/resolve_method_benchmark_env.sh" attention_optuna)}"
export ENV_PATH
export METHOD_BENCHMARK_EXPORT_ROOT="${ROOT}"
PY="${ENV_PATH}/bin/python"

submit_job() {
  local partition="$1"
  shift
  local options=()
  if [[ -n "$ACCOUNT" ]]; then options+=(-A "$ACCOUNT"); fi
  if [[ -n "$partition" ]]; then options+=(-p "$partition"); fi
  sbatch --parsable "${options[@]}" "$@"
}

env -u PYTHONPATH PYTHONNOUSERSITE=1 \
  "${PY}" "${ROOT}/environment_attention_optuna/check_runtime.py"

write_bootstrap_record() {
  printf 'stage\tjob_id\ninit\t%s\ncontroller\t%s\n' "$1" "$2" > "${BOOTSTRAP_RECORD}.tmp"
  mv -- "${BOOTSTRAP_RECORD}.tmp" "$BOOTSTRAP_RECORD"
}

submit_bootstrap() {
  local INIT_ID="" CTL_ID="" active_jobs INIT_EXPORTS
  if [[ -f "$BOOTSTRAP_RECORD" ]]; then
    INIT_ID="$(awk '$1 == "init" {print $2}' "$BOOTSTRAP_RECORD")"
    CTL_ID="$(awk '$1 == "controller" {print $2}' "$BOOTSTRAP_RECORD")"
    if [[ -n "$CTL_ID" && "$CTL_ID" == "${SLURM_JOB_ID:-}" && -f "${OUT_DIR}/run_manifest.json" ]]; then
      return 0
    fi
    active_jobs="$(squeue --noheader --user "$(id -un)" --name=envAttInit,envAttCtl \
      --states=all --format='%i %T %r' | awk '$3 != "DependencyNeverSatisfied" &&
        $2 !~ /^(BOOT_FAIL|CANCELLED|COMPLETED|DEADLINE|FAILED|NODE_FAIL|OUT_OF_MEMORY|PREEMPTED|REVOKED|TIMEOUT)$/ {print $1}')"
    if ! grep -Fxq -- "$INIT_ID" <<< "$active_jobs"; then INIT_ID=""; fi
    if [[ -n "$CTL_ID" && ( -n "$INIT_ID" || -f "${OUT_DIR}/run_manifest.json" ) ]] &&
       grep -Fxq -- "$CTL_ID" <<< "$active_jobs"; then
      echo "[WAIT] controller job $CTL_ID is queued or running"
      exit 0
    fi
  fi
  if [[ -f "${OUT_DIR}/run_manifest.json" && -z "$INIT_ID" ]]; then return 0; fi
  INIT_EXPORTS="ALL,METHOD_BENCHMARK_EXPORT_ROOT=${ROOT},ENV_PATH=${ENV_PATH},OUT_DIR=${OUT_DIR},MODALITY=${MODALITY},OUTER_FOLD=${OUTER_FOLD},METADATA=${METADATA},SPLIT_MANIFEST=${SPLIT_MANIFEST},RUN_INDEX=${RUN_INDEX},REPORTS_DIR=${REPORTS_DIR},SHARED_ASSET_MANIFEST=${SHARED_ASSET_MANIFEST},PRIMARY_SEED=${PRIMARY_SEED},SAMPLER_SEED=${SAMPLER_SEED}"
  if [[ -z "$INIT_ID" ]]; then
    INIT_ID="$(submit_job "${CONTROLLER_PARTITION}" \
      -J envAttInit -N 1 -n 1 -c 4 --mem=16G -t 08:00:00 \
      --export="$INIT_EXPORTS" \
      -o "${BOOTSTRAP_LOG_DIR}/init_%j.out" -e "${BOOTSTRAP_LOG_DIR}/init_%j.err" \
      "${HERE}/init.slurm")"
    INIT_ID="${INIT_ID%%;*}"
    write_bootstrap_record "$INIT_ID" ""
  fi
  CTL_ID="$(submit_job "${CONTROLLER_PARTITION}" \
    -J envAttCtl -N 1 -n 1 -c 1 --mem=4G -t 02:00:00 \
    --dependency="afterok:${INIT_ID}" --kill-on-invalid-dep=yes \
    -o "${BOOTSTRAP_LOG_DIR}/controller_%j.out" -e "${BOOTSTRAP_LOG_DIR}/controller_%j.err" \
    --wrap "MODALITY='${MODALITY}' OUT_DIR='${OUT_DIR}' OUTER_FOLD='${OUTER_FOLD}' ACCOUNT='${ACCOUNT}' PARTITION='${PARTITION}' CONTROLLER_PARTITION='${CONTROLLER_PARTITION}' ARRAY_THROTTLE='${ARRAY_THROTTLE}' MEMORY='${MEMORY}' TIME_LIMIT='${TIME_LIMIT}' METADATA='${METADATA}' SPLIT_MANIFEST='${SPLIT_MANIFEST}' RUN_INDEX='${RUN_INDEX}' REPORTS_DIR='${REPORTS_DIR}' PRIMARY_SEED='${PRIMARY_SEED}' SAMPLER_SEED='${SAMPLER_SEED}' CONDA_OFFLINE=1 bash '${HERE}/submit.sh'")"
  CTL_ID="${CTL_ID%%;*}"
  write_bootstrap_record "$INIT_ID" "$CTL_ID"
  printf 'stage=initialization job_id=%s controller_job_id=%s\n' "$INIT_ID" "$CTL_ID"
  exit 0
}

BOOTSTRAP_RECORD="${OUT_DIR}.bootstrap_jobs.tsv"
if [[ ! -f "${OUT_DIR}/run_manifest.json" ||
      ( -f "$BOOTSTRAP_RECORD" && ! -d "${OUT_DIR}/waves" && ! -f "${OUT_DIR}/COMPLETE.json" ) ]]; then
  BOOTSTRAP_LOG_DIR="${OUT_DIR}.bootstrap_logs"
  mkdir -p "$BOOTSTRAP_LOG_DIR"
  exec 9>"${BOOTSTRAP_LOG_DIR}/submit.lock"
  flock 9
  submit_bootstrap
  exec 9>&-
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
  submit_job "${PARTITION}" \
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
  submit_job "${CONTROLLER_PARTITION}" \
    -J envAttCtl -N 1 -n 1 -c 1 --mem=4G -t 02:00:00 \
    --dependency="afterok:${dependency}" \
    -o "${OUT_DIR}/logs/controller_%j.out" \
    -e "${OUT_DIR}/logs/controller_%j.err" \
    --wrap "set -euo pipefail; export LD_LIBRARY_PATH='${ENV_PATH}/lib':\${LD_LIBRARY_PATH:-}; export PYTHONNOUSERSITE=1; unset PYTHONPATH; '${PY}' '${ROOT}/environment_attention_optuna/workflow.py' ${command} --out-dir '${OUT_DIR}'; MODALITY='${MODALITY}' OUT_DIR='${OUT_DIR}' OUTER_FOLD='${OUTER_FOLD}' ACCOUNT='${ACCOUNT}' PARTITION='${PARTITION}' CONTROLLER_PARTITION='${CONTROLLER_PARTITION}' ARRAY_THROTTLE='${ARRAY_THROTTLE}' MEMORY='${MEMORY}' TIME_LIMIT='${TIME_LIMIT}' METADATA='${METADATA}' SPLIT_MANIFEST='${SPLIT_MANIFEST}' RUN_INDEX='${RUN_INDEX}' REPORTS_DIR='${REPORTS_DIR}' bash '${HERE}/submit.sh'"
}

if [[ -f "${OUT_DIR}/final_refit_manifest.tsv" ]]; then
  JOB_ID="$(submit_array "${OUT_DIR}/final_refit_manifest.tsv" envAttFinal)"
  AGG_ID="$(submit_job "${CONTROLLER_PARTITION}" \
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

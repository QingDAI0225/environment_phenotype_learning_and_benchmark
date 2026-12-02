#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="${BENCHMARK_WORKSPACE:-${PROJECT_ROOT:-$PWD}}"
export PROJECT_ROOT


SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BENCHMARK_REPO=$(cd "${SCRIPT_DIR}/../../.." && pwd)
export BENCHMARK_REPO
DATA_ROOT=${DATA_ROOT:-${PROJECT_ROOT}/embedding_results/method_benchmark_data_20260503}
fragment_dir=${ONT_FRAGMENT_DIR:-$PROJECT_ROOT/ont_fragments}
if [[ -n ${OUT_DIR:-} && $(realpath -m -- "$OUT_DIR") == "$(realpath -m -- "$fragment_dir")" ]]; then
  unset OUT_DIR
fi
OUT_DIR=${ONT_KRAKEN_ROOT:-${OUT_DIR:-${DATA_ROOT}/analyses/ont_kraken2}}
DB_STORE=${DB_STORE:-${PROJECT_ROOT}/reference/kraken2}
DB_ROOT=${DB_ROOT:-${KRAKEN2_DB:-${DB_STORE}/k2_pluspfp_full_20260226}}
SOURCE_FASTAS=${SOURCE_FASTAS:-${PROJECT_ROOT}/ont_fastas}
MD5_MANIFEST=${MD5_MANIFEST:-${BENCHMARK_REPO}/metadata/core_fasta_md5.tsv}
ACCOUNT=${ACCOUNT:-}
PARTITION=${PARTITION:-}
ARRAY_THROTTLE=${ARRAY_THROTTLE:-4}
SCHED_ARGS=()
[[ -n "${ACCOUNT}" ]] && SCHED_ARGS+=(-A "${ACCOUNT}")
[[ -n "${PARTITION}" ]] && SCHED_ARGS+=(-p "${PARTITION}")

[[ -f ${MD5_MANIFEST} && -d ${SOURCE_FASTAS} ]] || {
  printf '[ERROR] missing audited core FASTAs or MD5 manifest\n' >&2
  exit 1
}
if [[ ${DRY_RUN:-0} == 1 ]]; then
  printf 'database=%s\noutput=%s\naccount=%s partition=%s throttle=%s\n' \
    "${DB_ROOT}" "${OUT_DIR}" "${ACCOUNT}" "${PARTITION}" "${ARRAY_THROTTLE}"
  printf 'stages=download_and_verify_164GiB_reference,verify_150_fastas,smoke_1,full_2_to_150,audit\n'
  exit 0
fi

mkdir -p "${OUT_DIR}/logs"
export OUT_DIR DB_STORE DB_ROOT SOURCE_FASTAS MD5_MANIFEST
export METHOD_BENCHMARK_DATA_ROOT=${DATA_ROOT}
export METHOD_BENCHMARK_EXPORT_ROOT=${BENCHMARK_REPO}

exec 9<"$OUT_DIR"
flock -x 9
journal="$OUT_DIR/jobs.tsv"
header=$'stage\tjob_id\tdependency'
records=("$header")
if [[ -s $journal ]]; then
  mapfile -t records < "$journal"
  if [[ ${records[0]} != "$header" ]] || (( ${#records[@]} > 6 )); then
    echo "Invalid submission record: $journal" >&2
    exit 1
  fi
fi

declare -A job_ids
next_record=1
submit_stage() {
  local stage=$1 dependency=$2 script=$3 log_name=$4
  shift 4
  local id saved_stage saved_dependency
  if (( next_record < ${#records[@]} )); then
    IFS=$'\t' read -r saved_stage id saved_dependency <<< "${records[next_record]}"
    if [[ $saved_stage != "$stage" || ! $id =~ ^[0-9]+$ || $saved_dependency != "$dependency" ]]; then
      echo "Unexpected $stage entry in $journal" >&2
      return 1
    fi
  else
    local args=("${SCHED_ARGS[@]}" "$@")
    if [[ -n $dependency ]]; then args+=(--dependency="$dependency"); fi
    id=$(sbatch --parsable "${args[@]}" \
      -o "$OUT_DIR/logs/$log_name.out" -e "$OUT_DIR/logs/$log_name.err" \
      --export=ALL "$SCRIPT_DIR/$script" 9<&-)
    id=${id%%;*}
    if [[ ! $id =~ ^[0-9]+$ ]]; then
      echo "Unexpected Slurm job ID for $stage: $id" >&2
      return 1
    fi
    if [[ ! -s $journal ]]; then printf '%s\n' "$header" > "$journal"; fi
    printf '%s\t%s\t%s\n' "$stage" "$id" "$dependency" >> "$journal"
  fi
  job_ids[$stage]=$id
  ((next_record+=1))
}

submit_stage database '' prepare_fixed_pluspfp_20260226.slurm database_%j
submit_stage inputs '' prepare_full_pluspfp_inputs.slurm inputs_%j
submit_stage smoke "afterok:${job_ids[database]}:${job_ids[inputs]}" run_full_pluspfp_sample.slurm smoke_%A_%a --array=1
submit_stage remaining_reads "afterok:${job_ids[smoke]}" run_full_pluspfp_sample.slurm reads_%A_%a --array="2-150%$ARRAY_THROTTLE"
submit_stage audit "afterok:${job_ids[remaining_reads]}" audit_outputs.slurm audit_%j
printf '[JOBS] %s\n' "$journal"

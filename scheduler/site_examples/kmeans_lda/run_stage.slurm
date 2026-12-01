#!/usr/bin/env bash
set -euo pipefail
BENCHMARK_REPO="${BENCHMARK_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT

ROOT=${PROJECT_ROOT}
RUN_ROOT="$ROOT/embedding_results/method_benchmark_data_20260503/analyses/kmeans_lda_reproduction_v1"
CODE="${BENCHMARK_REPO}/kmeans_lda"
PY="$ROOT/conda_envs/method_benchmark_ml_v2/bin/python"
PACKED="$ROOT/embedding_results/method_benchmark_data_20260503/feature_cache/anchor_allocation_shift0_l20_4kb_l2_seed20260819_schema2"
export PYTHONPATH="$CODE/shared${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

case "${STAGE:?}" in
  codebook)
    KS=(64 128 256 512)
    task=$((SLURM_ARRAY_TASK_ID-1))
    fold=$((task%6+1))
    group=$((task/6))
    rep=$((group/4+1))
    K="${KS[$((group%4))]}"
    "$PY" "$CODE/lda/build_fully_nested_codebooks.py" \
      --packed-dir "$PACKED" \
      --out-dir "$RUN_ROOT/codebooks/codebook_rep_${rep}/k${K}/outer_fold_${fold}" \
      --outer-fold "$fold" --k "$K" --seed "$((20260819+1000*rep))" \
      --sampling-seed 20260819 --batch-size 8192
    ;;
  fit)
    task=$((SLURM_ARRAY_TASK_ID-1))
    rep=$((task/3+1))
    lda_rep=$((task%3+1))
    args=()
    for K in 64 128 256 512; do
      args+=(--candidate-dir "$RUN_ROOT/codebooks/codebook_rep_${rep}/k${K}")
    done
    "$PY" "$CODE/lda/run_nested_cv.py" "${args[@]}" \
      --out-dir "$RUN_ROOT/replications/codebook_${rep}_lda_${lda_rep}" \
      --representation lda --require-codebook-provenance \
      --seed "$((20260819+100000+1000*lda_rep))"
    ;;
  aggregate)
    "$PY" "$CODE/lda/aggregate_replications.py" --run-root "$RUN_ROOT"
    ;;
  *) echo "Unknown STAGE=$STAGE" >&2; exit 2 ;;
esac

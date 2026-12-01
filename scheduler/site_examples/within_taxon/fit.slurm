#!/usr/bin/env bash
#SBATCH --job-name=withinTaxon
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:00:00
#SBATCH --constraint=sapphirerapids
#SBATCH --array=1-1000
#SBATCH --output=within_taxon_%A_%a.log
set -euo pipefail
: "${REPO_ROOT:?Set REPO_ROOT to the repository directory}"
: "${BENCHMARK_WORKSPACE:?Set BENCHMARK_WORKSPACE to the benchmark data directory}"
: "${WITHIN_TAXON_PYTHON:?Set WITHIN_TAXON_PYTHON to the method_benchmark_ml_v2 Python executable}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONPATH
cd "$REPO_ROOT"
"$WITHIN_TAXON_PYTHON" - "$SLURM_ARRAY_TASK_ID" <<'PY'
import sys
sys.path.insert(0,'within_taxon')
from run import run_unit
task=int(sys.argv[1]);rep='evo2' if task<=500 else 'tnf'
chunk=task if task<=500 else task-500
for permutation in range(10*(chunk-1)+1,10*chunk+1):
    run_unit(permutation,rep)
PY

#!/usr/bin/env bash
#SBATCH -J ontLenParent
#SBATCH -A chsi
#SBATCH -p chsi
#SBATCH --qos=normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 03:00:00
#SBATCH -o %x_%j.out
#SBATCH -e %x_%j.err

set -euo pipefail
BENCHMARK_REPO="${BENCHMARK_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
ROOT="${BENCHMARK_WORKSPACE:?Set BENCHMARK_WORKSPACE to your data directory}"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONPATH
exec "${PYTHON:-python}" \
  "${BENCHMARK_REPO}/read_length_ablation/aggregate_parents.py" \
  --method evo2

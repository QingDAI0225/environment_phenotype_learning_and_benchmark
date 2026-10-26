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
#SBATCH -o /work/qd33/DNA_language_model/embedding_results/method_benchmark_data_20260503/analyses/ont_core_read_length_ablation_v1/logs/%x_%j.out
#SBATCH -e /work/qd33/DNA_language_model/embedding_results/method_benchmark_data_20260503/analyses/ont_core_read_length_ablation_v1/logs/%x_%j.err

set -euo pipefail
ROOT=/work/qd33/DNA_language_model
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONPATH
exec "$ROOT/conda_envs/method_benchmark_ml_20260819_recovered/bin/python" \
  "$ROOT/git_export/method_benchmark_reproduction_20261005/read_length_ablation/aggregate_parents.py" \
  --method evo2

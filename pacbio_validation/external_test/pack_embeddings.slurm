#!/usr/bin/env bash
#SBATCH --job-name=pacbioPack
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/pack_%j.out
#SBATCH --error=slurm_logs/pack_%j.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
PACKAGE="$ROOT/git_export/metagenomic_environment_benchmark_release"
"$ROOT/conda_envs/method_benchmark_ml_v2/bin/python" "$PACKAGE/pacbio_validation/external_test/pack_embeddings.py"

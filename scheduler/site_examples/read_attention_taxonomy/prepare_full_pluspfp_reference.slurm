#!/usr/bin/env bash
#SBATCH --job-name=mbK2FullDB
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
exec bash ${PROJECT_ROOT}/git_export/metagenomic_environment_benchmark_release/read_attention_taxonomy/prepare_fixed_pluspfp_20260226.slurm

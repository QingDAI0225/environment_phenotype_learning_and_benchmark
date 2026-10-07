#!/usr/bin/env bash
#SBATCH --job-name=pacbioModelSHA
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/model_sha_%j.out
#SBATCH --error=slurm_logs/model_sha_%j.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}/pacbio_validation/external_test
MODEL="$ROOT/evo2_cache/hf_cache/hub/models--arcinstitute--evo2_7b/snapshots/bda0089f92582d5baabf0f22d9fc85f3588f6b58/evo2_7b.pt"
[[ -s "$MODEL" ]]
sha256sum "$MODEL" > "$ROOT/EVO2_MODEL_SHA256.txt"
touch "$MODEL"

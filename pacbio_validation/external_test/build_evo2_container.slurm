#!/usr/bin/env bash
#SBATCH --job-name=pacbioEvoBuild
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=slurm_logs/evo2_build_%j.out
#SBATCH --error=slurm_logs/evo2_build_%j.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
ROOT=${PROJECT_ROOT}
OUT="$ROOT/pacbio_validation/external_test"
DEF="$ROOT/embedding_results/method_benchmark_data_20260503/analyses/evo2_end_to_end_audit_v1/recovered_aws_source/Singularity.evo2_7b_light.def"
SIF="$OUT/container/evo2_7b_light.sif"
mkdir -p "$OUT/container"
export APPTAINER_TMPDIR="${TMPDIR:-/tmp}/pacbio_evo2_build_${SLURM_JOB_ID}"
export APPTAINER_CACHEDIR="${PROJECT_ROOT}/.apptainer_cache"
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
[[ "$(sha256sum "$DEF" | cut -d' ' -f1)" == '3f3f2ca95ce78539abf185ee6d8ee9ba69379e7866e4232069f0e3d20cdae7e8' ]]
if [[ ! -s "$SIF" ]]; then
  apptainer build --fakeroot "$SIF" "$DEF" || apptainer build "$SIF" "$DEF"
fi
apptainer exec "$SIF" python3 -c 'from importlib.metadata import version; print("Evo2", version("evo2"), "Torch", version("torch"))'
sha256sum "$SIF" > "$OUT/container/evo2_7b_light.sif.sha256"
touch "$SIF"

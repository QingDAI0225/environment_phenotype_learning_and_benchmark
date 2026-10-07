#!/usr/bin/env bash
#SBATCH -J evoRaw150Replay
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 6
#SBATCH --mem=32G
#SBATCH -t 24:00:00
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT
AWS_REMOTE="${AWS_REMOTE:-}"
PROJECT=${PROJECT_ROOT}
AUDIT=$PROJECT/embedding_results/method_benchmark_data_20260503/analyses/evo2_end_to_end_audit_v1
TASK=${SLURM_ARRAY_TASK_ID:?submit with --array=1-150}
MANIFEST=$AUDIT/core150_raw_sra_manifest.tsv
INDEX=$PROJECT/embedding_results/method_benchmark_data_20260503/formal_backup_embeddings_20260705/metadata/core_run_index_subset.tsv
read -r RUN BIOSAMPLE REMOTE ENVIRONMENT EXPECTED_SHA < <(python - "$MANIFEST" "$INDEX" "$TASK" <<'PY'
import csv,sys
with open(sys.argv[1],newline='') as handle:
    row=list(csv.DictReader(handle,delimiter='\t'))[int(sys.argv[3])-1]
with open(sys.argv[2],newline='') as handle:
    index={r['run_accession']:r for r in csv.DictReader(handle,delimiter='\t')}
print(row['run_accession'],row['biosample_accession'],row['remote_sra'],
      index[row['run_accession']]['environment'],row['sha256_if_download_verified'] or '-')
PY
)
test -n "$RUN" && test -n "$REMOTE"
module load SRA-Toolkit/3.0.0-rhel8
TMP=/tmp/${USER}-evo2-raw-replay-${SLURM_JOB_ID}-${TASK}
mkdir -p "$TMP/raw" "$TMP/generated" "$TMP/archived"
export APPTAINER_CACHEDIR=$PROJECT/.apptainer_cache
export APPTAINER_TMPDIR=$TMP/apptainer
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
RCLONE=(apptainer exec --bind "${PROJECT_ROOT},/tmp" docker://rclone/rclone rclone)
"${RCLONE[@]}" copy "${REMOTE%/*}" "$TMP/raw" --include "/${RUN}.sra"
SRA=$TMP/raw/$RUN.sra
test -s "$SRA"
if [[ "$EXPECTED_SHA" != '-' ]]; then
  printf '%s  %s\n' "$EXPECTED_SHA" "$SRA" | sha256sum --check
fi
printf 'run_accession\tenvironment_primary\tsra_path\n%s\t%s\t%s\n' "$RUN" "$ENVIRONMENT" "$SRA" > "$TMP/selected.tsv"
python "$PROJECT/git_export/metagenomic_environment_benchmark_release/raw_read_preparation/sample_fixed_length_fragments_shift0_rc.py" \
  --selected-runs "$TMP/selected.tsv" --task-id 1 --fragment-len 4000 --reads-per-run 2000 --out-dir "$TMP/generated"
FASTA_REMOTE="${FASTA_REMOTE:?Set FASTA_REMOTE to the archived FASTA directory}"
"${RCLONE[@]}" copy "$FASTA_REMOTE" "$TMP/archived" --include "/${BIOSAMPLE}.fasta"
python "$PROJECT/git_export/metagenomic_environment_benchmark_release/raw_read_preparation/verify_regenerated_shift0.py" \
  "$TMP/generated/$RUN.fragments.fasta" "$TMP/archived/$BIOSAMPLE.fasta" "$AUDIT/raw_to_fasta_full_units/${TASK}.FASTA_PARITY.json"
rm -rf "$TMP"

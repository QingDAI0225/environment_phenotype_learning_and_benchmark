#!/usr/bin/env bash
#SBATCH --job-name=benchmarkRelease
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/benchmark_release_%j.out
#SBATCH --error=slurm_logs/benchmark_release_%j.err
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PROJECT_ROOT

PROJECT=${PROJECT_ROOT}
PACKAGE="${RELEASE_PACKAGE:-$PROJECT/git_export/metagenomic_environment_benchmark_release}"
[[ -f "$PACKAGE/manuscript_evaluation/build_manuscript_results.py" ]]
EVALUATION="$PACKAGE/manuscript_evaluation"
PYTHON="$PROJECT/conda_envs/method_benchmark_ml_20260819_recovered/bin/python"
cd "$PROJECT"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1

"$PYTHON" "$EVALUATION/build_manuscript_results.py"
"$PYTHON" "$EVALUATION/summarize_core_oof_confusion.py"
"$PYTHON" "$EVALUATION/plot_core_oof_confusion.py"
"$PYTHON" "$EVALUATION/export_overleaf_core_table.py"
"$PYTHON" "$EVALUATION/test_time_saturation/aggregate.py"
"$PYTHON" "$EVALUATION/collect_manuscript_outputs.py"

PACKAGE_PATH="$PACKAGE" "$PYTHON" - <<'PY'
import csv
import hashlib
import os
from pathlib import Path

root = Path(os.environ["PACKAGE_PATH"])
out = root / "manuscript_outputs"
manifest = out / "RESULT_FILES.tsv"
rows = list(csv.DictReader(manifest.open(), delimiter="\t"))
allowed = {Path(row["file"]) for row in rows}
if len(rows) != len(allowed):
    raise RuntimeError("Duplicate publication result paths")
for path in out.rglob("*"):
    if path.is_file() and path.relative_to(out) not in allowed | {Path("README.md"), Path("RESULT_FILES.tsv")}:
        path.unlink()
for row in rows:
    path = out / row["file"]
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise RuntimeError(f"Publication result checksum mismatch: {path}")
code = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in {".py", ".slurm", ".sh"})
with (root / "CODE_SHA256.tsv").open("w", newline="") as handle:
    writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
    writer.writerow(("path", "sha256"))
    for path in code:
        writer.writerow((path.relative_to(root), hashlib.sha256(path.read_bytes()).hexdigest()))
pacbio = root / "pacbio_validation"
with (pacbio / "RESULT_SHA256.tsv").open("w", newline="") as handle:
    writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
    writer.writerow(("path", "sha256", "bytes"))
    for path in sorted(p for p in pacbio.rglob("*") if p.is_file() and p.suffix in {".tsv", ".json", ".npz", ".pdf", ".png", ".txt"} and p.name != "RESULT_SHA256.tsv"):
        writer.writerow((path.relative_to(pacbio), hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_size))
print(f"Release verified: {len(code)} scripts, {len(rows)} manuscript results")
PY

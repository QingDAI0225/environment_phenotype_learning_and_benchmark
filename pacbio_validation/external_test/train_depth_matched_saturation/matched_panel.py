"""Sample order and evaluation inputs shared by the depth-matched PacBio models."""
import csv
import hashlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from method_reports import checked_evaluation_panels

ROOT = Path(os.environ.get("BENCHMARK_WORKSPACE") or os.environ.get("PROJECT_ROOT") or Path(__file__).resolve().parents[5])
PANEL = ROOT / "pacbio_validation/external_test"
OUT = PANEL / "train_depth_matched_saturation"
FIXED = PANEL / "test_time_saturation"
ANALYSES = ROOT / "embedding_results/method_benchmark_data_20260503/analyses"
MANIFEST = PANEL / "fragment_manifest.tsv"
METADATA = Path(__file__).resolve().parents[1] / "metadata"
DEPTHS = (5, 10, 20, 50, 100, 300, 500, 1000, 1500, 2000)
CLASSES = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def ordered_samples(path=MANIFEST):
    rows = sorted(read_tsv(path), key=lambda r: (r["environment"], r["benchmark_project_id"], r["biosample_accession"]))
    if not rows or len({r["biosample_accession"] for r in rows}) != len(rows):
        raise ValueError(f"Expected distinct PacBio BioSamples in {path}")
    return rows


def evaluation_groups_path():
    path = PANEL / "evaluation_groups.tsv"
    return path if path.is_file() else METADATA / "evaluation_groups.tsv"


def evaluation_panels(samples):
    return checked_evaluation_panels(samples, read_tsv(evaluation_groups_path()))

"""Canonical inputs shared by matched-depth retraining controls."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "environment_attention_optuna"), str(ROOT / "shared"), str(ROOT / "taxonomy")]

from io_utils import read_tsv, write_json_immutable, write_tsv_immutable  # noqa: E402
from method_benchmark_common import load_core_rows  # noqa: E402
from splits import split_sample_ids, validate_sample_mapping  # noqa: E402
from summarize_kraken2_reports import parse_report  # noqa: E402

DEPTHS = (5, 10, 20, 50, 100, 300, 500, 1000, 1500, 2000)
ENVIRONMENTS = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")


def normalized_probabilities(values: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(values, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[1] != 5 or not np.isfinite(probabilities).all():
        raise RuntimeError("Invalid class probability matrix")
    if np.any(probabilities < -1e-8):
        raise RuntimeError("Negative class probability")
    probabilities = np.maximum(probabilities, 0.0)
    totals = probabilities.sum(axis=1, keepdims=True)
    if np.any(totals <= 0) or np.any(np.abs(totals - 1) > 1e-4):
        raise RuntimeError("Class probabilities do not sum to one")
    return probabilities / totals


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def panel(source_root: Path, selected_depth_root: Path | None, subset_manifest: Path,
          depth: int, fold: int) -> tuple[dict, dict, list[dict], set[str], set[str]]:
    source = json.loads((source_root / f"outer_fold_{fold:02d}" / "run_manifest.json").read_text())
    if source["class_probability_order"] != list(ENVIRONMENTS):
        raise RuntimeError("Unexpected source class order")
    for name in ("core_run_index_subset.tsv",):
        asset = source["inputs"][name]
        if sha256(Path(asset["path"])) != asset["sha256"]:
            raise RuntimeError(f"Changed source asset: {name}")
    if selected_depth_root is not None:
        selected = selected_depth_root / f"depth_{depth:04d}" / f"outer_fold_{fold:02d}"
        if not (selected / "COMPLETE.json").is_file():
            raise RuntimeError(f"Incomplete depth-specific Evo2 reference: {selected}")
        depth_complete = json.loads((selected / "COMPLETE.json").read_text())
        if depth_complete["run_manifest_sha256"] != sha256(selected / "run_manifest.json"):
            raise RuntimeError(f"Changed depth-specific Evo2 manifest: {selected}")
        depth_run = json.loads((selected / "run_manifest.json").read_text())
        source_manifest = source_root / f"outer_fold_{fold:02d}" / "run_manifest.json"
        expected = {
            str(source_manifest.resolve()): sha256(source_manifest),
            str(Path(source["split_manifest"]).resolve()): sha256(Path(source["split_manifest"])),
            str(Path(source["embedding"]["run_index"]).resolve()): sha256(Path(source["embedding"]["run_index"])),
            str(subset_manifest.resolve()): sha256(subset_manifest),
        }
        for path, digest in expected.items():
            if depth_run["inputs"].get(path) != digest:
                raise RuntimeError(f"Depth-specific Evo2 reference uses different input: {path}")
        if int(depth_run["depth"]) != depth or int(depth_run["outer_fold"]) != fold:
            raise RuntimeError("Depth-specific Evo2 reference has different depth or fold")
    core_rows = load_core_rows(Path(source["embedding"]["run_index"]))
    split_rows = read_tsv(Path(source["split_manifest"]))
    validate_sample_mapping(core_rows, split_rows)
    core = {row["biosample_accession"]: row for row in core_rows}
    train = set().union(*(split_sample_ids(split_rows, fold, inner, "inner_train") for inner in range(1, 6)))
    test = split_sample_ids(split_rows, fold, 0, "outer_test")
    historical = read_tsv(source_root / f"outer_fold_{fold:02d}" / "outer_ensemble_predictions.tsv")
    if {row["sample_id"] for row in historical} != test:
        raise RuntimeError("Canonical outer-test samples differ from historical Evo2 run")
    if len(train) != 125 or len(test) != 25 or train & test:
        raise RuntimeError("Invalid canonical outer split")
    projects = lambda ids: {core[s]["source_bioproject_accession"] for s in ids}
    if projects(train) & projects(test):
        raise RuntimeError("Source BioProject leakage in outer split")
    for inner in range(1, 6):
        inner_train = split_sample_ids(split_rows, fold, inner, "inner_train")
        validation = split_sample_ids(split_rows, fold, inner, "inner_validation")
        if len(inner_train) != 100 or len(validation) != 25 or inner_train | validation != train:
            raise RuntimeError(f"Invalid inner split {inner}")
        if projects(inner_train) & projects(validation):
            raise RuntimeError(f"Source BioProject leakage in inner split {inner}")
    return source, core, split_rows, train, test


def read_ids(subset_manifest: Path, depth: int, samples: set[str]) -> dict[tuple[int, str], set[str]]:
    from embedding_depth_retrain.dataset import read_subsets
    return read_subsets(subset_manifest, depth, samples)


def kraken_counts(report_root: Path, depth: int, samples: set[str], rank: str,
                  replicates: range) -> tuple[dict[tuple[int, str], dict[str, int]], dict[str, str]]:
    counts = {}
    hashes = {}
    for rep in replicates:
        for sample in sorted(samples):
            path = report_root / "reports" / f"{sample}.k{depth}.r{rep}.report.tsv"
            if not path.is_file():
                raise RuntimeError(f"Missing Kraken2 report: {path}")
            parsed = parse_report(path)
            if parsed["total_reads"] != depth:
                raise RuntimeError(f"Report depth mismatch: {path}")
            vector = parsed[f"{rank}_counts"]
            if any(value < 0 for value in vector.values()):
                raise RuntimeError(f"Negative clade count: {path}")
            counts[(rep, sample)] = vector
            hashes[str(path.resolve())] = sha256(path)
    return counts, hashes


def manifest(inputs: list[Path], implementation: list[Path], **protocol: object) -> dict:
    return {
        "schema": 1, **protocol,
        "inputs": {str(path.resolve()): sha256(path) for path in inputs},
        "implementation": {str(path.resolve()): sha256(path) for path in implementation},
    }


def checked_complete(output: Path, identity: dict) -> bool:
    path = output / "COMPLETE.json"
    if not path.is_file():
        return False
    saved = json.loads(path.read_text())
    if saved.get("identity") != identity:
        raise RuntimeError(f"Completed run identity mismatch: {path}")
    for name, digest in saved["artifacts"].items():
        if sha256(output / name) != digest:
            raise RuntimeError(f"Completed artifact changed: {output / name}")
    return True


def complete(output: Path, identity: dict, artifacts: list[str]) -> None:
    write_json_immutable(output / "COMPLETE.json", {
        "identity": identity,
        "artifacts": {name: sha256(output / name) for name in artifacts},
    })

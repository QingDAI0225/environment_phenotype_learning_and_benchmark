"""Canonical inputs shared by matched-depth retraining controls."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path[:0] = [str(REPO / "taxonomy/environment_attention_optuna"), str(REPO / "evo2_abmil")]

from io_utils import write_json_immutable, write_tsv_immutable


DEPTHS = (5, 10, 20, 50, 100, 300, 500, 1000, 1500, 2000)
ENVIRONMENTS = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_ids(subset_manifest: Path, depth: int, samples: set[str]) -> dict[tuple[int, str], set[str]]:
    from embedding_depth_retrain.dataset import read_subsets
    return read_subsets(subset_manifest, depth, samples)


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

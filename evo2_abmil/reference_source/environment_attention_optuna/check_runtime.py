#!/usr/bin/env python3
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "shared"))
sys.path.insert(0, str(ROOT / "attention_mil"))

import method_benchmark_common as common  # noqa: E402
import run_nested_racing_trial as runner  # noqa: E402
import run_read_level_inference as runtime  # noqa: E402


def main() -> None:
    expected_common = (ROOT / "shared" / "method_benchmark_common.py").resolve()
    expected_runtime = (ROOT / "attention_mil" / "run_read_level_inference.py").resolve()
    expected_runner = (ROOT / "attention_mil" / "run_nested_racing_trial.py").resolve()
    if Path(common.__file__).resolve() != expected_common:
        raise RuntimeError(f"Imported unexpected shared runtime: {common.__file__}")
    if Path(runtime.__file__).resolve() != expected_runtime:
        raise RuntimeError(f"Imported unexpected Attention MIL runtime: {runtime.__file__}")
    if Path(runner.__file__).resolve() != expected_runner:
        raise RuntimeError(f"Imported unexpected Attention MIL runner: {runner.__file__}")

    parameters = list(inspect.signature(common.load_matrix_and_metadata).parameters)
    if parameters != [
        "rows",
        "path_column",
        "layer_label",
        "reads_per_biosample",
        "seed",
        "embedding_mode",
        "embedding_asset_identities",
    ]:
        raise RuntimeError(f"Unexpected load_matrix_and_metadata signature: {parameters}")

    matrix = np.zeros((2, 4), dtype=np.float32)
    metadata = [
        {
            "environment": "Gut",
            "benchmark_project_id": "project",
            "source_bioproject_accession": "source",
            "biosample_accession": "sample",
            "run_accession": "run",
            "read_id": f"read{index}",
            "embedding_path": f"read{index}.npy",
        }
        for index in range(2)
    ]
    bag_result = runtime.build_bag_inputs(matrix, metadata)
    if not isinstance(bag_result, tuple) or len(bag_result) != 5:
        raise RuntimeError("build_bag_inputs must return exactly five values")
    print("[READY] Attention MIL runtime imports and interfaces are compatible")


if __name__ == "__main__":
    main()

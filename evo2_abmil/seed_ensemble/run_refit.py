#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "reference_source" / "environment_attention_optuna"))

from io_utils import read_tsv  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-manifest", type=Path, required=True)
    parser.add_argument("--task-id", type=int, required=True)
    args = parser.parse_args()
    matches = [row for row in read_tsv(args.task_manifest) if int(row["task_id"]) == args.task_id]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one refit task {args.task_id}, observed {len(matches)}")
    task = matches[0]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "reference_source" / "shared")
    subprocess.run([
        sys.executable,
        str(ROOT / "reference_source" / "environment_attention_optuna" / "run_unit.py"),
        "--run-dir", task["source_run_dir"],
        "--task-manifest", task["fold_task_manifest"],
        "--task-id", task["fold_task_id"],
        "--device", "cuda",
    ], check=True, env=environment)


if __name__ == "__main__":
    main()

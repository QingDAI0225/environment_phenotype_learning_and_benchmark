#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from method_benchmark_common import read_tsv, write_tsv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_root = Path(args.run_root)
    rows = []
    selected_counts: Counter[str] = Counter()
    for codebook_replication in range(1, 4):
        for lda_replication in range(1, 4):
            result_dir = run_root / "replications" / f"codebook_{codebook_replication}_lda_{lda_replication}"
            summary_path = result_dir / "environment_prediction_summary.json"
            selected_path = result_dir / "selected_candidates.tsv"
            if not summary_path.is_file() or not selected_path.is_file():
                raise RuntimeError(f"Incomplete replication: {result_dir}")
            summary = json.loads(summary_path.read_text())
            selected = read_tsv(selected_path)
            for row in selected:
                selected_counts[row["candidate_id"]] += 1
            rows.append(
                {
                    "codebook_replication": codebook_replication,
                    "lda_replication": lda_replication,
                    "accuracy": float(summary["accuracy"]),
                    "macro_f1": float(summary["macro_f1"]),
                    "log_loss": float(summary["log_loss"]),
                    "selected_candidates_by_outer_fold": json.dumps(
                        [row["candidate_id"] for row in selected]
                    ),
                }
            )
    write_tsv(
        run_root / "replication_summary.tsv",
        rows,
        [
            "codebook_replication",
            "lda_replication",
            "accuracy",
            "macro_f1",
            "log_loss",
            "selected_candidates_by_outer_fold",
        ],
    )
    for group_field, output_name in (
        ("codebook_replication", "codebook_replication_summary.tsv"),
        ("lda_replication", "lda_replication_summary.tsv"),
    ):
        group_rows = []
        for group_value in range(1, 4):
            values = np.asarray(
                [row["macro_f1"] for row in rows if row[group_field] == group_value],
                dtype=np.float64,
            )
            group_rows.append(
                {
                    group_field: group_value,
                    "macro_f1_mean": float(values.mean()),
                    "macro_f1_sd": float(values.std(ddof=1)),
                    "macro_f1_min": float(values.min()),
                    "macro_f1_max": float(values.max()),
                }
            )
        write_tsv(
            run_root / output_name,
            group_rows,
            [group_field, "macro_f1_mean", "macro_f1_sd", "macro_f1_min", "macro_f1_max"],
        )
    macro_f1 = np.asarray([row["macro_f1"] for row in rows], dtype=np.float64)
    accuracy = np.asarray([row["accuracy"] for row in rows], dtype=np.float64)
    output = {
        "protocol": "three_codebook_by_three_lda_seed_crossed_stability",
        "n_replications": len(rows),
        "macro_f1_mean": float(macro_f1.mean()),
        "macro_f1_sd": float(macro_f1.std(ddof=1)),
        "macro_f1_min": float(macro_f1.min()),
        "macro_f1_max": float(macro_f1.max()),
        "accuracy_mean": float(accuracy.mean()),
        "accuracy_sd": float(accuracy.std(ddof=1)),
        "selected_candidate_counts": dict(sorted(selected_counts.items())),
    }
    temporary = run_root / "seed_stability_summary.json.tmp"
    temporary.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    temporary.replace(run_root / "seed_stability_summary.json")
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

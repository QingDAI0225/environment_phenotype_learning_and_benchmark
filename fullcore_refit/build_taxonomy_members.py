#!/usr/bin/env python3
"""Freeze full-core refit members from accepted 2,000-fragment selections."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

from common import fullcore_root, FIXED_SEEDS, sha256_file, write_json, write_tsv
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from staged_output import stage_report

PROJECT = Path(os.environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[3])))
DATA = PROJECT / "embedding_results/method_benchmark_data_20260503/analyses"
OUT = fullcore_root(PROJECT) / "inputs"
XGB = DATA / "ont_taxonomy_matched_depth/results/xgb"
ENET = DATA / "ont_taxonomy_full_depth/elastic_net"


def build_tables(methods, stage, destination):
    all_sources = []
    for name in methods:
        method, rank = name.split("_")
        rows = []
        for fold in range(1, 7):
            if method == "xgb":
                selected = XGB / rank / "depth_2000/train_rep_01" / f"outer_fold_{fold:02d}/selected_candidate.json"
                config = json.loads(selected.read_text())["config"]
            else:
                selected = ENET / f"{rank}_level/environment_prediction/multinomial_elastic_net_nested_outerfold/fold_{fold}_selected_summary.tsv"
                with selected.open(newline="") as handle:
                    config = next(csv.DictReader(handle, delimiter="\t"))
            filename = f"{name}_fold_{fold:02d}_selected.tsv"
            write_tsv(stage / filename, [config])
            config_path = str(destination / filename)
            config_hash = sha256_file(stage / filename)
            source_hash = sha256_file(selected)
            all_sources.append({"method": method, "rank": rank, "fold": fold, "source": str(selected),
                                "sha256": source_hash, "config": config_path, "config_sha256": config_hash})
            for seed_index, seed in enumerate(FIXED_SEEDS[:3], 1):
                rows.append({"task_id": len(rows) + 1, "member_id": f"fold{fold:02d}_seed{seed_index:02d}",
                             "source_outer_fold": fold, "seed_index": seed_index, "seed": seed,
                             "method": method, "rank": rank, "config_path": config_path,
                             "config_sha256": config_hash, "source_sha256": source_hash})
        write_tsv(stage / f"{name}_members.tsv", rows)
    n_members = len(all_sources) * len(FIXED_SEEDS[:3])
    write_json(stage / "taxonomy_selections.json", {"n_sources": len(all_sources), "n_members": n_members,
                                                    "seeds": FIXED_SEEDS[:3], "sources": all_sources,
                                                    "implementation_sha256": sha256_file(Path(__file__))})
    return n_members


def main() -> None:
    methods = [f"{method}_{rank}" for method in ("xgb", "enet") for rank in ("family", "genus", "species")]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["all", *methods], default="all")
    requested = parser.parse_args().method
    destination = OUT if requested == "all" else OUT / requested
    with stage_report(destination, "taxonomy_selections.json") as stage:
        n_members = build_tables(methods if requested == "all" else [requested], stage, destination)
    print(f"Prepared {n_members} taxonomy full-core refits in {destination}")


if __name__ == "__main__":
    main()

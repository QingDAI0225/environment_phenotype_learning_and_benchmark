#!/usr/bin/env python3
"""Freeze full-core refit members from accepted 2,000-fragment selections."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from common import FIXED_SEEDS, sha256_file, write_json, write_tsv

PROJECT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[3])))
DATA = PROJECT / "embedding_results/method_benchmark_data_20260503/analyses"
OUT = DATA / "challenging_panel_current_v1/inputs"
XGB = DATA / "taxonomy_training_matched_fullpluspfp_v1/results/xgb"
ENET = DATA / "taxonomy_pinned_kraken_reproduction_v1/elastic_net"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    all_sources = []
    for method, root in (("xgb", XGB), ("enet", ENET)):
        for rank in ("family", "genus", "species"):
            rows = []
            for fold in range(1, 7):
                if method == "xgb":
                    selected = root / rank / "depth_2000/train_rep_01" / f"outer_fold_{fold:02d}/selected_candidate.json"
                    config = json.loads(selected.read_text())["config"]
                else:
                    selected = root / f"{rank}_level/environment_prediction/multinomial_elastic_net_nested_outerfold/fold_{fold}_selected_summary.tsv"
                    with selected.open(newline="") as handle:
                        config = next(csv.DictReader(handle, delimiter="\t"))
                config_path = OUT / f"{method}_{rank}_fold_{fold:02d}_selected.tsv"
                write_tsv(config_path, [config])
                all_sources.append({"method": method, "rank": rank, "fold": fold,
                                    "source": str(selected), "sha256": sha256_file(selected),
                                    "config": str(config_path), "config_sha256": sha256_file(config_path)})
                for seed_index, seed in enumerate(FIXED_SEEDS[:3], 1):
                    rows.append({"task_id": len(rows) + 1, "member_id": f"fold{fold:02d}_seed{seed_index:02d}",
                                 "source_outer_fold": fold, "seed_index": seed_index, "seed": seed,
                                 "method": method, "rank": rank, "config_path": str(config_path),
                                 "config_sha256": sha256_file(config_path), "source_sha256": sha256_file(selected)})
            write_tsv(OUT / f"{method}_{rank}_members.tsv", rows)
    write_json(OUT / "taxonomy_selections.json", {"n_sources": 36, "n_members": 108,
                                                  "seeds": FIXED_SEEDS[:3], "sources": all_sources,
                                                  "implementation_sha256": sha256_file(Path(__file__))})
    print(f"Frozen 108 taxonomy full-core refits in {OUT}")


if __name__ == "__main__":
    main()

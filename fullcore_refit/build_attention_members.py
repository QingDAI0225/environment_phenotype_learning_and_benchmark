#!/usr/bin/env python3
"""Freeze ABMIL refit members from the accepted 2,000-fragment configurations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import fullcore_root, FIXED_SEEDS, sha256_file, write_json, write_tsv

PROJECT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[3])))
DATA = PROJECT / "embedding_results/method_benchmark_data_20260503/analyses"
OUT = fullcore_root(PROJECT) / "inputs"


def freeze(method: str, rank: str, n_seeds: int) -> list[dict[str, object]]:
    rows = []
    for fold in range(1, 7):
        if method == "evo2_abmil":
            path = DATA / "ont_evo2_depth/units/depth_2000" / f"outer_fold_{fold:02d}/selected_candidate.json"
        else:
            path = DATA / "ont_taxonomy_full_depth/abmil" / rank / f"outer_fold_{fold:02d}/selected_candidate.json"
        selected = json.loads(path.read_text())
        candidate = selected["candidate"] if method == "evo2_abmil" else json.loads(selected["candidate_json"])
        for seed_index, seed in enumerate(FIXED_SEEDS[:n_seeds], 1):
            rows.append({"task_id": len(rows) + 1,
                         "member_id": f"fold{fold:02d}_seed{seed_index:02d}",
                         "source_outer_fold": fold, "seed_index": seed_index, "seed": seed,
                         "selected_refit_epoch": int(selected["selected_refit_epoch"]),
                         "candidate_json": json.dumps(candidate, sort_keys=True, separators=(",", ":")),
                         "selected_candidate_path": str(path), "selected_candidate_sha256": sha256_file(path),
                         "modality": "embedding" if method == "evo2_abmil" else "taxonomy",
                         "rank": rank})
    return rows


def main() -> None:
    ranks = ("family", "genus", "species")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("all", "evo2_abmil", *(f"taxonomy_abmil_{r}" for r in ranks)), default="all")
    method = parser.parse_args().method
    OUT.mkdir(parents=True, exist_ok=True)
    n_taxonomy = n_evo2 = 0
    for rank in ranks:
        if method in ("all", f"taxonomy_abmil_{rank}"):
            rows = freeze("taxonomy_abmil", rank, 3)
            write_tsv(OUT / f"taxonomy_abmil_{rank}_members.tsv", rows)
            n_taxonomy += len(rows)
    if method in ("all", "evo2_abmil"):
        for seeds in (3, 10):
            rows = freeze("evo2_abmil", "none", seeds)
            write_tsv(OUT / f"evo2_abmil_{seeds}seed_members.tsv", rows)
        n_evo2 = len(rows)
    stem = "attention" if method == "all" else method
    write_json(OUT / f"{stem}_selections.json", {"n_taxonomy_members": n_taxonomy, "n_evo2_members": n_evo2,
               "fixed_seeds": list(FIXED_SEEDS), "implementation_sha256": sha256_file(Path(__file__))})
    print(f"Prepared {n_taxonomy} taxonomy and {n_evo2} Evo2 ABMIL members")



if __name__ == "__main__":
    main()

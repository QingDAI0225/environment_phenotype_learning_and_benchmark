#!/usr/bin/env python3
"""Index completed external ABMIL refits that exactly match final core selections."""
from __future__ import annotations

import json
from pathlib import Path

from common import FIXED_SEEDS, read_tsv, sha256_file, write_json, write_tsv

PROJECT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[3])))
DATA = PROJECT / "embedding_results/method_benchmark_data_20260503/analyses"
OLD = DATA / "challenging_panel_fullcore_refit_stability_v2"
NEW = DATA / "challenging_panel_current_v1"
FINAL = DATA / "abmil_reconstructed_index_parity_v1/units/depth_2000"


def main() -> None:
    old_rows = read_tsv(OLD / "inputs/embedding_attention_members.tsv")
    assert len(old_rows) == 18
    adopted = []
    for old in old_rows:
        fold, seed_idx = int(old["source_outer_fold"]), int(old["seed_index"])
        selected = FINAL / f"outer_fold_{fold:02d}/selected_candidate.json"
        final = json.loads(selected.read_text())
        assert json.loads(old["candidate_json"]) == final["candidate"]
        assert int(old["selected_refit_epoch"]) == int(final["selected_refit_epoch"])
        assert int(old["seed"]) == FIXED_SEEDS[seed_idx - 1]
        source = OLD / "embedding/members" / f"member_{old['member_id']}"
        complete = json.loads((source / "COMPLETE.json").read_text())
        assert complete["task"]["candidate_json"] == old["candidate_json"]
        assert complete["predictions_sha256"] == sha256_file(source / "predictions.tsv")
        assert complete["model_sha256"] == sha256_file(source / "model.pt")
        cache = OLD / "embedding_pca_cache" / f"pca_{final['candidate']['pca_dim']}"
        cache_meta = json.loads((cache / "COMPLETE.json").read_text())
        assert cache_meta["identity"]["panel_complete_sha256"] == sha256_file(
            DATA / "anchor_allocation_challenging_panel_v1/packed_panel/COMPLETE.json")
        assert cache_meta["identity"]["core_complete_sha256"] == sha256_file(
            DATA.parent / "feature_cache/anchor_allocation_shift0_l20_4kb_l2_seed20260819_schema2/COMPLETE.json")
        target = NEW / "evo2_abmil_3seed/members" / f"member_{old['member_id']}"
        target.mkdir(parents=True, exist_ok=True)
        predictions = target / "predictions.tsv"
        if predictions.exists():
            assert sha256_file(predictions) == complete["predictions_sha256"]
        else:
            predictions.write_bytes((source / "predictions.tsv").read_bytes())
        identity = {"member_id": old["member_id"], "final_selected_candidate": str(selected),
                    "final_selected_sha256": sha256_file(selected),
                    "source_model": str(source / "model.pt"), "source_model_sha256": complete["model_sha256"],
                    "source_predictions_sha256": complete["predictions_sha256"],
                    "pca_cache_complete_sha256": sha256_file(cache / "COMPLETE.json"),
                    "seed": int(old["seed"]), "refit_epoch": int(old["selected_refit_epoch"])}
        write_json(target / "ADOPTED.json", identity)
        adopted.append(identity)
    write_tsv(NEW / "inputs/evo2_abmil_3seed_adopted.tsv", adopted)
    write_json(NEW / "inputs/evo2_abmil_3seed_adoption.json", {
        "n_members": len(adopted), "selection_equivalence": "all_six_exact_candidate_and_epoch_matches",
        "source_code": "identical_flexible_encoder_model_and_functionally_identical_inference_source",
        "panel_packed_sha256": sha256_file(DATA / "anchor_allocation_challenging_panel_v1/packed_panel/COMPLETE.json"),
        "members": adopted, "implementation_sha256": sha256_file(Path(__file__))})
    print(f"Adopted {len(adopted)} exact-current Evo2 ABMIL external members")


if __name__ == "__main__":
    main()

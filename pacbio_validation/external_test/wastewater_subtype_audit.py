#!/usr/bin/env python3
"""Audit specimen types behind the PacBio Wastewater panel labels."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from build_evaluation_groups import classify_wastewater
from summarize import CLASSES, METHODS, lda_replications, read, to_predictions, write

ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[4])))
OUT = Path(__file__).resolve().parent
SELECTED = ROOT / "pacbio_validation/data/panel_20_per_environment/selected_biosamples.tsv"
CORE = ROOT / "git_export/metagenomic_environment_benchmark/metadata/core_samples.tsv"
ONT_CHALLENGE = ROOT / "git_export/metagenomic_environment_benchmark/metadata/outer_panel_project_descriptions.tsv"
CANDIDATES = ROOT / "pacbio_validation/data/screen_20261005/final_all_sample_decisions.tsv"
GROUPS = OUT / "evaluation_groups.tsv"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    all_selected = read(SELECTED)
    all_ids = [r["biosample"] for r in all_selected]
    selected = [r for r in all_selected if r["environment"] == "wastewater"]
    if len(selected) != 39 or len({r["biosample"] for r in selected}) != 39:
        raise ValueError("Wastewater panel must contain 39 distinct BioSamples")
    assignments = {r["biosample"]: r for r in read(GROUPS)}
    by_id = {r["biosample"]: r for r in selected}
    grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in selected:
        group = assignments[row["biosample"]]["evaluation_panel"]
        grouped[(group, classify_wastewater(row)[0])].append(row["biosample"])
    expected = {("canonical", "influent"): 3,
                ("challenging", "activated_sludge"): 3,
                ("challenging", "effluent"): 3,
                ("challenging", "sludge"): 3,
                ("challenging", "digester"): 10,
                ("excluded", "activated_sludge"): 12,
                ("excluded", "pilot_plant_material_unspecified"): 5}
    if {key: len(value) for key, value in grouped.items()} != expected:
        raise ValueError("Wastewater subtype counts changed")
    identifiers = [r["biosample"] for r in selected]
    all_index = {sample: index for index, sample in enumerate(all_ids)}
    detail = [{"source_panel": r["panel"], "evaluation_panel": assignments[r["biosample"]]["evaluation_panel"],
               "subtype": classify_wastewater(r)[0], "bioproject": r["bioproject"],
               "biosample": r["biosample"], "run": r["run"], "source_title": r["source_title"],
               "sample_title": r["sample_title"], "isolation_source": r["isolation_source"]}
              for r in selected]
    summary = []
    inputs = {str(SELECTED): sha(SELECTED), str(CORE): sha(CORE)}
    for method in METHODS:
        prediction_path = OUT / method / "ensemble/predictions.tsv"
        inputs[str(prediction_path)] = sha(prediction_path)
        if method == "kmeans_lda":
            for rep in range(1, 10):
                for fold in range(1, 7):
                    path = OUT / method / "members" / f"member_fold{fold:02d}_seed{rep:02d}/predictions.tsv"
                    inputs[str(path)] = sha(path)
            rep_predictions = lda_replications(all_ids)
        else:
            rep_predictions = [to_predictions(read(prediction_path), all_ids)]
        for (panel, name), samples in sorted(grouped.items()):
            predicted = Counter()
            for rep in rep_predictions:
                for sample in samples:
                    predicted[rep[all_index[sample]]] += 1
            n_rep = len(rep_predictions)
            summary.append({"evaluation_panel": panel, "subtype": name, "n_samples": len(samples),
                            "n_bioprojects": len({by_id[s]["bioproject"] for s in samples}),
                            "method": method, "n_replications": n_rep,
                            "correct_mean": predicted["Wastewater"] / n_rep,
                            **{f"pred_{label}": predicted[label] / n_rep for label in CLASSES}})
    core_rows = [r for r in read(CORE) if r["environment"] == "Wastewater"]
    if len(core_rows) != 30:
        raise ValueError("ONT core Wastewater count changed")
    challenge_projects = [r for r in read(ONT_CHALLENGE) if r["environment"] == "Wastewater"]
    candidate_rows = [r for r in read(CANDIDATES) if r["environment"] == "wastewater"]
    detail_path = OUT / "pacbio_wastewater_specimens.tsv"
    summary_path = OUT / "pacbio_wastewater_subtype_predictions.tsv"
    write(detail_path, detail)
    write(summary_path, summary)
    audit = {"ont_training_sub_env_counts": dict(Counter(r["sub_env"] or "<missing>" for r in core_rows)),
             "ont_challenging_projects": challenge_projects,
             "pacbio_candidate_decisions": dict(Counter(r["decision"] for r in candidate_rows)),
             "pacbio_subtype_counts": {f"{panel}/{name}": count for (panel, name), count in expected.items()},
             "subtype_rule": "Specimen metadata and fixed-seed panel replacement; all environment labels and predictions unchanged",
             "input_sha256": {**inputs, str(GROUPS): sha(GROUPS), str(ONT_CHALLENGE): sha(ONT_CHALLENGE),
                              str(CANDIDATES): sha(CANDIDATES)}, "script_sha256": sha(Path(__file__)),
             "output_sha256": {p.name: sha(p) for p in (detail_path, summary_path)}}
    (OUT / "pacbio_wastewater_subtype_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print("[COMPLETE] 39 PacBio Wastewater BioSamples; six source subtypes")


if __name__ == "__main__":
    main()

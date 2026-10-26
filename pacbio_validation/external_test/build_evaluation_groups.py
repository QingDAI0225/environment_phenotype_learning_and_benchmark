#!/usr/bin/env python3
"""Assign specimen-aware PacBio evaluation groups without changing class labels."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[4])))
SELECTED = ROOT / "pacbio_validation/data/panel_20_per_environment/selected_biosamples.tsv"
CONFIRMED = ROOT / "pacbio_validation/data/screen_20261005/final_confirmed_samples.tsv"
OUT = Path(__file__).resolve().parent


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def classify_wastewater(row: dict[str, str]) -> tuple[str, str]:
    """Return (specimen type, evaluation group), using metadata only."""
    if row["environment"] != "wastewater":
        raise ValueError("Expected a Wastewater row")
    if row["bioproject"] == "PRJEB83306":
        prefix = row["sample_title"][:3].upper()
        return {"INF": ("influent", "canonical"),
                "EFF": ("effluent", "challenging"),
                "SLU": ("sludge", "challenging")}[prefix]
    text = " ".join(row[key] for key in ("source_title", "sample_title", "isolation_source")).lower()
    if "digester" in text:
        return "digester", "challenging"
    if "sludge" in text:
        return "activated_sludge", "excluded"
    if (row["panel"] == "canonical" and row["isolation_source"] == "wastewater"
            and "biological nutrient removal pilot plant" in text):
        return "pilot_plant_material_unspecified", "excluded"
    raise ValueError(f"Unresolved Wastewater specimen: {row['biosample']}")


def main() -> None:
    selected = read(SELECTED)
    confirmed = {row["biosample"]: row for row in read(CONFIRMED)}
    if len(selected) != 148 or len({row["biosample"] for row in selected}) != 148:
        raise ValueError("Selected PacBio panel changed")
    if not {row["biosample"] for row in selected}.issubset(confirmed):
        raise ValueError("Selected sample missing from confirmed source audit")
    rows = []
    for row in selected:
        source = confirmed[row["biosample"]]
        if source["decision"] != "confirmed" or source["environment"] != row["environment"]:
            raise ValueError(f"Source confirmation mismatch: {row['biosample']}")
        if row["environment"] == "wastewater":
            specimen_type, group = classify_wastewater(row)
        else:
            specimen_type, group = "not_wastewater", row["panel"]
        rows.append({"biosample": row["biosample"], "run": row["run"],
                     "bioproject": row["bioproject"], "environment": row["environment"],
                     "source_panel": row["panel"], "evaluation_panel": group,
                     "specimen_type": specimen_type, "sample_title": row["sample_title"],
                     "isolation_source": row["isolation_source"]})
    sludge_candidates = [row for row in rows if row["environment"] == "wastewater"
                         and row["specimen_type"] == "activated_sludge"
                         and row["source_panel"] == "canonical"]
    if len(sludge_candidates) != 15 or len({row["bioproject"] for row in sludge_candidates}) != 15:
        raise ValueError("Expected 15 distinct-project activated-sludge replacement candidates")
    ranked = sorted(sludge_candidates,
                    key=lambda row: hashlib.sha256(
                        f"42\t{row['bioproject']}\t{row['biosample']}".encode()).hexdigest())
    replacements = ranked[:3]
    for row in replacements:
        row["evaluation_panel"] = "challenging"
    counts = Counter((row["environment"], row["evaluation_panel"]) for row in rows)
    if counts[("wastewater", "canonical")] != 3 or counts[("wastewater", "challenging")] != 19 or counts[("wastewater", "excluded")] != 17:
        raise ValueError(f"Unexpected revised Wastewater allocation: {counts}")
    if Counter(row["evaluation_panel"] for row in rows) != {"canonical": 47, "challenging": 84, "excluded": 17}:
        raise ValueError("Unexpected total panel allocation")
    output = OUT / "evaluation_groups.tsv"
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    audit = {"rule": "Move the three verified PRJEB83306 influent BioSamples to canonical. Replace them in challenging with three distinct-project activated-sludge BioSamples from the original canonical group, selected by SHA256 of fixed seed 42, BioProject and BioSample. Exclude the other 17 original-canonical Wastewater BioSamples from formal panel and combined scores; retain their source records and frozen predictions. All five-class labels and per-sample predictions remain unchanged.",
             "replacement_seed": 42,
             "challenging_sludge_replacements": [{key: row[key] for key in ("bioproject", "biosample", "run")}
                                                for row in replacements],
             "source_selected_sha256": sha(SELECTED), "source_confirmed_sha256": sha(CONFIRMED),
             "script_sha256": sha(Path(__file__)), "output_sha256": sha(output),
             "panel_counts": dict(Counter(row["evaluation_panel"] for row in rows)),
             "wastewater_subtypes": dict(Counter(row["specimen_type"] for row in rows if row["environment"] == "wastewater"))}
    (OUT / "evaluation_groups.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print("[COMPLETE] canonical=47 challenging=84 excluded=17; combined=131")


if __name__ == "__main__":
    main()

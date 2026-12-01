#!/usr/bin/env python3
"""Build the PacBio panel from screened runs, read QC and specimen metadata."""
import argparse
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from panel_sampling import ENVIRONMENTS, QUOTAS, choose_project_diverse, read_tsv, write_tsv


def classify_wastewater(row: dict[str, str]) -> tuple[str, str]:
    """Return (specimen type, evaluation group), using metadata only."""
    if row["environment"] != "wastewater":
        raise ValueError("Expected a Wastewater row")
    if row["bioproject"] == "PRJEB83306":
        prefix = row["sample_title"][:3].upper()
        return {"INF": ("influent", "typical"),
                "EFF": ("effluent", "challenging"),
                "SLU": ("sludge", "challenging")}[prefix]
    text = " ".join(row[key] for key in ("source_title", "sample_title", "isolation_source")).lower()
    if "digester" in text:
        return "digester", "challenging"
    if "sludge" in text:
        return "activated_sludge", "excluded"
    if (row["panel"] == "typical" and row["isolation_source"] == "wastewater"
            and "biological nutrient removal pilot plant" in text):
        return "pilot_plant_material_unspecified", "excluded"
    raise ValueError(f"Unresolved Wastewater specimen: {row['biosample']}")


def build_groups(register, exclusions, notes):
    by_sample = {r["biosample"]: r for r in register}
    if len(by_sample) != len(register) or len({r["run"] for r in register}) != len(register):
        raise ValueError("Duplicate BioSample or run in the screened register")
    excluded = {r["run"] for r in exclusions}
    for row in exclusions:
        if by_sample[row["biosample"]]["run"] != row["run"]:
            raise ValueError(f"Read QC accession mismatch for {row['biosample']}")
    available = defaultdict(list)
    for row in register:
        if row["decision"] == "confirmed" and row["run"] not in excluded:
            available[row["panel"], row["environment"]].append(row)
    selected = []
    for panel, quotas in QUOTAS.items():
        for env in ENVIRONMENTS:
            selected.extend(choose_project_diverse(available[panel, env], quotas[env], 42, panel, env))
    selected.sort(key=lambda r: (list(QUOTAS).index(r["panel"]), ENVIRONMENTS.index(r["environment"]), r["bioproject"], r["biosample"]))
    reviewed = {}
    for note in notes:
        sample = note["biosample"]
        row = by_sample[sample]
        if (row["bioproject"] != note["bioproject"] or row["environment"].capitalize() != note["environment"]
                or row["run"] in excluded or row["decision"] != "confirmed" or sample in reviewed):
            raise ValueError(f"Inconsistent specimen record for {sample}")
        reviewed[sample] = {"Typical": "typical", "Challenging": "challenging"}[note["panel"]]
        if note["selection"] == "specimen inclusion":
            selected.append(row)
        elif note["selection"] != "quota":
            raise ValueError(f"Unknown selection rule for {sample}")
    groups = []
    for row in selected:
        specimen, group = (classify_wastewater(row) if row["environment"] == "wastewater"
                           else ("not_wastewater", reviewed.get(row["biosample"], row["panel"])))
        groups.append({"biosample": row["biosample"], "run": row["run"], "bioproject": row["bioproject"],
                       "environment": row["environment"], "source_panel": row["panel"], "evaluation_panel": group,
                       "specimen_type": specimen, "sample_title": row["sample_title"], "isolation_source": row["isolation_source"]})
    sludge = [r for r in groups if r["specimen_type"] == "activated_sludge" and r["source_panel"] == "typical"]
    if len(sludge) != 15 or len({r["bioproject"] for r in sludge}) != len(sludge):
        raise ValueError("Unexpected activated-sludge candidate projects")
    for row in sorted(sludge, key=lambda r: hashlib.sha256(f"42\t{r['bioproject']}\t{r['biosample']}".encode()).digest())[:3]:
        row["evaluation_panel"] = "challenging"
    counts = Counter(r["evaluation_panel"] for r in groups)
    members = {r["biosample"] for r in groups}
    if counts != {"typical": 48, "challenging": 85, "excluded": 17} or len(members) != len(groups) or not reviewed.keys() <= members:
        raise ValueError(f"Unexpected evaluation panel: {counts}")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "metadata/evaluation_groups.tsv")
    parser.add_argument("--download-manifest", type=Path, help="Write accessions and FASTQ URLs for the sampler")
    parser.add_argument("--publication-output", type=Path, help="Write the samples in the two evaluation panels")
    args = parser.parse_args()
    register = read_tsv(HERE.parent / "data/screen_20261005/final_confirmed_samples.tsv")
    groups = build_groups(register,
                          read_tsv(HERE / "metadata/read_qc_exclusions.tsv"), read_tsv(HERE / "metadata/specimen_notes.tsv"))
    write_tsv(args.output, groups, list(groups[0]))
    if args.publication_output:
        samples = [{"evaluation_panel": r["evaluation_panel"].capitalize(),
                    "environment": r["environment"].capitalize(), "source_bioproject_accession": r["bioproject"],
                    "biosample_accession": r["biosample"], "run_accession": r["run"],
                    "sample_title": r["sample_title"], "isolation_source": r["isolation_source"]}
                   for r in groups if r["evaluation_panel"] != "excluded"]
        write_tsv(args.publication_output, samples, list(samples[0]))
    if args.download_manifest:
        source = {r["biosample"]: r for r in register}
        fields = ["panel", "environment", "bioproject", "biosample", "run", "public_fastq_url"]
        runs = [{k: source[r["biosample"]][k] for k in fields} for r in groups]
        write_tsv(args.download_manifest, runs, fields)
    print(args.output)


if __name__ == "__main__":
    main()

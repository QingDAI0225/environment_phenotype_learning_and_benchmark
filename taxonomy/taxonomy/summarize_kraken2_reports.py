#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path


ROOT = Path(
    os.environ.get(
        "KRAKEN2_ANALYSIS_ROOT",
        str(Path(os.environ.get("PROJECT_ROOT", os.environ.get("BENCHMARK_WORKSPACE", "."))) / 'embedding_results/method_benchmark_data_20260503/analyses/kraken2_frag4000_by_biosample_20260506'),
    )
)
REPORT_DIR = ROOT / "reports"
MANIFEST = ROOT / "kraken2_frag4000_biosample_manifest.tsv"
SUMMARY_DIR = ROOT / "summaries"

RANK_LABELS = {
    "F": "family",
    "G": "genus",
    "S": "species",
}


def sanitize_taxon_name(name: str) -> str:
    clean = " ".join(name.strip().split())
    return clean


def load_manifest() -> list[dict[str, str]]:
    with MANIFEST.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def parse_report(report_path: Path) -> dict[str, object]:
    total_reads = 0
    unclassified_reads = 0
    rank_counts: dict[str, dict[str, int]] = {label: {} for label in RANK_LABELS.values()}

    with report_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if not line:
                continue
            fields = line.split("\t")
            if len(fields) < 6:
                continue
            clade_reads = int(fields[1])
            rank_code = fields[3]
            name = sanitize_taxon_name(fields[5])

            if name == "unclassified":
                unclassified_reads = clade_reads
                total_reads += clade_reads
                continue
            if name == "root":
                total_reads += clade_reads
                continue

            if rank_code in RANK_LABELS:
                rank_counts[RANK_LABELS[rank_code]][name] = clade_reads

    if total_reads == 0:
        raise ValueError(f"Failed to parse total reads from {report_path}")

    summaries: dict[str, object] = {
        "total_reads": total_reads,
        "unclassified_reads": unclassified_reads,
    }
    for rank_label, counts in rank_counts.items():
        classified_at_rank = sum(counts.values())
        summaries[f"{rank_label}_classified_reads"] = classified_at_rank
        summaries[f"{rank_label}_other_assigned_reads"] = (
            total_reads - unclassified_reads - classified_at_rank
        )
        summaries[f"{rank_label}_counts"] = counts
    return summaries


def write_rank_tables(
    rows: list[dict[str, str]], parsed: dict[str, dict[str, object]], rank_label: str
) -> None:
    long_path = SUMMARY_DIR / f"{rank_label}_level_long.tsv"
    wide_path = SUMMARY_DIR / f"{rank_label}_level_wide.tsv"

    taxa = sorted(
        {
            taxon
            for biosample in parsed.values()
            for taxon in biosample[f"{rank_label}_counts"].keys()
        }
    )
    long_fields = [
        "biosample_accession",
        "environment",
        "benchmark_project_id",
        "run_accession",
        "total_reads",
        "unclassified_reads",
        "classified_reads",
        "other_assigned_reads",
        "taxon_name",
        "read_count",
    ]
    with long_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=long_fields, delimiter="\t")
        writer.writeheader()
        for row in rows:
            biosample = row["biosample_accession"]
            summary = parsed[biosample]
            counts = summary[f"{rank_label}_counts"]
            for taxon in taxa:
                count = counts.get(taxon, 0)
                if count == 0:
                    continue
                writer.writerow(
                    {
                        "biosample_accession": biosample,
                        "environment": row["environment"],
                        "benchmark_project_id": row["benchmark_project_id"],
                        "run_accession": row["run_accession"],
                        "total_reads": summary["total_reads"],
                        "unclassified_reads": summary["unclassified_reads"],
                        "classified_reads": summary[f"{rank_label}_classified_reads"],
                        "other_assigned_reads": summary[f"{rank_label}_other_assigned_reads"],
                        "taxon_name": taxon,
                        "read_count": count,
                    }
                )

    wide_fields = [
        "biosample_accession",
        "environment",
        "benchmark_project_id",
        "run_accession",
        "total_reads",
        "unclassified_reads",
        "classified_reads",
        "other_assigned_reads",
    ] + taxa
    with wide_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=wide_fields, delimiter="\t")
        writer.writeheader()
        for row in rows:
            biosample = row["biosample_accession"]
            summary = parsed[biosample]
            counts = summary[f"{rank_label}_counts"]
            output = {
                "biosample_accession": biosample,
                "environment": row["environment"],
                "benchmark_project_id": row["benchmark_project_id"],
                "run_accession": row["run_accession"],
                "total_reads": summary["total_reads"],
                "unclassified_reads": summary["unclassified_reads"],
                "classified_reads": summary[f"{rank_label}_classified_reads"],
                "other_assigned_reads": summary[f"{rank_label}_other_assigned_reads"],
            }
            for taxon in taxa:
                output[taxon] = counts.get(taxon, 0)
            writer.writerow(output)


def write_biosample_summary(rows: list[dict[str, str]], parsed: dict[str, dict[str, object]]) -> None:
    out_path = SUMMARY_DIR / "biosample_kraken2_rank_summary.tsv"
    fields = [
        "biosample_accession",
        "environment",
        "benchmark_project_id",
        "run_accession",
        "total_reads",
        "unclassified_reads",
        "family_classified_reads",
        "family_other_assigned_reads",
        "genus_classified_reads",
        "genus_other_assigned_reads",
        "species_classified_reads",
        "species_other_assigned_reads",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for row in rows:
            biosample = row["biosample_accession"]
            summary = parsed[biosample]
            writer.writerow(
                {
                    "biosample_accession": biosample,
                    "environment": row["environment"],
                    "benchmark_project_id": row["benchmark_project_id"],
                    "run_accession": row["run_accession"],
                    "total_reads": summary["total_reads"],
                    "unclassified_reads": summary["unclassified_reads"],
                    "family_classified_reads": summary["family_classified_reads"],
                    "family_other_assigned_reads": summary["family_other_assigned_reads"],
                    "genus_classified_reads": summary["genus_classified_reads"],
                    "genus_other_assigned_reads": summary["genus_other_assigned_reads"],
                    "species_classified_reads": summary["species_classified_reads"],
                    "species_other_assigned_reads": summary["species_other_assigned_reads"],
                }
            )


def main() -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser(description="Build the family, genus and species count tables")
    parser.add_argument("--reports", type=Path, help="ONT Kraken2 reports named BIOSAMPLE.report.tsv")
    args = parser.parse_args()
    if args.reports is None:
        rows = load_manifest()
    else:
        metadata = Path(__file__).resolve().parents[2] / "metadata/core_samples.tsv"
        with metadata.open(newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        for row in rows:
            row["report_path"] = str(args.reports / f"{row['biosample_accession']}.report.tsv")
    parsed: dict[str, dict[str, object]] = {}
    for row in rows:
        biosample = row["biosample_accession"]
        report_path = Path(row["report_path"])
        if not report_path.exists():
            raise FileNotFoundError(report_path)
        parsed[biosample] = parse_report(report_path)

    write_biosample_summary(rows, parsed)
    for rank_label in ("family", "genus", "species"):
        write_rank_tables(rows, parsed, rank_label)

    print(f"Wrote Kraken2 summaries under {SUMMARY_DIR}")


if __name__ == "__main__":
    main()

"""Compute Supplementary Fig. S2 from the 150 ONT Kraken2 reports."""
import argparse
import csv
import math
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = Path(os.environ.get("BENCHMARK_WORKSPACE") or os.environ.get("PROJECT_ROOT") or REPO)
ANALYSES = WORKSPACE / "embedding_results/method_benchmark_data_20260503/analyses"
ENVIRONMENTS = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")
RANKS = ("family", "genus", "species")
ELIGIBLE = {"family": "FGS", "genus": "GS", "species": "S"}
T_CRITICAL_95_DF29 = 2.04523


def rank_counts(report: Path) -> dict[str, int]:
    direct_total = 0
    unclassified = None
    root = None
    counts = {rank: 0 for rank in RANKS}
    with report.open() as handle:
        for line_number, line in enumerate(handle, 1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 6:
                raise RuntimeError(f"Invalid report row {report}:{line_number}")
            clade, direct, code = int(fields[1]), int(fields[2]), fields[3]
            if not code or clade < 0 or direct < 0 or direct > clade:
                raise RuntimeError(f"Invalid read counts or rank code: {report}:{line_number}")
            direct_total += direct
            if code == "U":
                unclassified = clade
            elif code == "R" and fields[4] == "1":
                root = clade
            for rank, prefixes in ELIGIBLE.items():
                if code[0] in prefixes:
                    counts[rank] += direct
    if root is None or direct_total != 2000 or root + (unclassified or 0) != 2000:
        raise RuntimeError(f"Invalid 2,000-read accounting: {report}")
    if not (counts["family"] >= counts["genus"] >= counts["species"]):
        raise RuntimeError(f"Nonnested direct-rank coverage: {report}")
    return counts


def summaries(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        for rank in RANKS:
            grouped[(str(row["environment"]), rank)].append(
                float(row[f"{rank}_classified_fraction"])
            )

    output: list[dict[str, object]] = []
    for environment in ENVIRONMENTS:
        for rank in RANKS:
            values = grouped[(environment, rank)]
            mean = statistics.fmean(values)
            sd = statistics.stdev(values)
            se = sd / math.sqrt(len(values))
            output.append({
                "environment": environment,
                "taxonomic_rank": rank,
                "n_samples": len(values),
                "mean_classified_fraction": mean,
                "sd_classified_fraction": sd,
                "se_classified_fraction": se,
                "ci95_lower": max(0.0, mean - T_CRITICAL_95_DF29 * se),
                "ci95_upper": min(1.0, mean + T_CRITICAL_95_DF29 * se),
                "median_classified_fraction": statistics.median(values),
                "min_classified_fraction": min(values),
                "max_classified_fraction": max(values),
            })
    return output


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=ANALYSES / "ont_kraken2/reports")
    parser.add_argument("--output", type=Path, default=ANALYSES / "ont_kraken2/kraken2_rank_classified_fraction_by_environment.tsv")
    args = parser.parse_args()
    with (REPO / "metadata/core_samples.tsv").open(newline="") as handle:
        samples = list(csv.DictReader(handle, delimiter="\t"))
    if (len({s["biosample_accession"] for s in samples}) != 150 or
            Counter(s["environment"] for s in samples) != {env: 30 for env in ENVIRONMENTS}):
        raise ValueError("Expected 30 distinct ONT core BioSamples per environment")
    rows = []
    for sample in samples:
        counts = rank_counts(args.reports / f"{sample['biosample_accession']}.report.tsv")
        rows.append({"environment": sample["environment"],
                     **{f"{rank}_classified_fraction": count / 2000 for rank, count in counts.items()}})
    result = summaries(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_tsv(args.output, result)
    print(f"Wrote {len(result)} rank and environment summaries to {args.output}")


if __name__ == "__main__":
    main()

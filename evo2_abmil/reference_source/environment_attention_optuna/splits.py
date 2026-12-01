from __future__ import annotations

from collections import defaultdict
from pathlib import Path

try:
    from .io_utils import read_tsv, write_tsv_immutable
except ImportError:
    from io_utils import read_tsv, write_tsv_immutable


ENVIRONMENTS = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")
MAPPING_FIELDS = (
    "biosample_accession",
    "environment",
    "benchmark_project_id",
    "source_bioproject_accession",
    "run_accession",
)


def canonical_sample_rows(rows: list[dict[str, object]]) -> list[dict[str, str]]:
    samples: dict[str, dict[str, str]] = {}
    for raw in rows:
        sample_id = str(raw["biosample_accession"])
        row = {field: str(raw[field]) for field in MAPPING_FIELDS}
        if sample_id in samples and samples[sample_id] != row:
            raise RuntimeError(f"Conflicting metadata for biosample {sample_id}")
        samples[sample_id] = row
    if len(samples) != 150:
        raise RuntimeError(f"Expected 150 unique core biosamples, observed {len(samples)}")
    by_environment: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in samples.values():
        by_environment[row["environment"]][row["benchmark_project_id"]] += 1
    if set(by_environment) != set(ENVIRONMENTS):
        raise RuntimeError(f"Unexpected environments: {sorted(by_environment)}")
    for environment in ENVIRONMENTS:
        counts = by_environment[environment]
        if len(counts) != 6 or set(counts.values()) != {5}:
            raise RuntimeError(
                f"Expected six five-sample projects for {environment}, observed {dict(counts)}"
            )
    group_names = {
        (environment, project): f"{environment} / Group {number}"
        for environment, projects in by_environment.items()
        for number, project in enumerate(sorted(projects), start=1)
    }
    for row in samples.values():
        row["benchmark_project_id"] = group_names[row["environment"], row["benchmark_project_id"]]
    return sorted(
        samples.values(),
        key=lambda row: (
            row["environment"],
            row["benchmark_project_id"],
            row["biosample_accession"],
        ),
    )


def build_split_rows(metadata_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    samples = canonical_sample_rows(metadata_rows)
    projects = {
        environment: sorted(
            {row["benchmark_project_id"] for row in samples if row["environment"] == environment}
        )
        for environment in ENVIRONMENTS
    }
    result: list[dict[str, object]] = []
    for outer_fold in range(1, 7):
        outer_heldout = {
            environment: projects[environment][outer_fold - 1]
            for environment in ENVIRONMENTS
        }
        outer_train = [
            row for row in samples
            if row["benchmark_project_id"] != outer_heldout[row["environment"]]
        ]
        outer_test = [row for row in samples if row not in outer_train]
        assert_source_projects_disjoint(outer_train, outer_test, f"outer fold {outer_fold}")
        for row in outer_test:
            result.append({
                **row,
                "outer_fold": outer_fold,
                "inner_fold_within_outer": 0,
                "split_role": "outer_test",
            })
        remaining_projects = {
            environment: [project for project in projects[environment] if project != outer_heldout[environment]]
            for environment in ENVIRONMENTS
        }
        for inner_fold in range(1, 6):
            inner_heldout = {
                environment: remaining_projects[environment][inner_fold - 1]
                for environment in ENVIRONMENTS
            }
            inner_train = [
                row for row in outer_train
                if row["benchmark_project_id"] != inner_heldout[row["environment"]]
            ]
            inner_validation = [row for row in outer_train if row not in inner_train]
            assert_source_projects_disjoint(
                inner_train,
                inner_validation,
                f"outer fold {outer_fold}, inner fold {inner_fold}",
            )
            for row in outer_train:
                role = (
                    "inner_validation"
                    if row["benchmark_project_id"] == inner_heldout[row["environment"]]
                    else "inner_train"
                )
                result.append({
                    **row,
                    "outer_fold": outer_fold,
                    "inner_fold_within_outer": inner_fold,
                    "split_role": role,
                })
    return result


def assert_source_projects_disjoint(
    training_rows: list[dict[str, str]], evaluation_rows: list[dict[str, str]], label: str
) -> None:
    training = {row["source_bioproject_accession"] for row in training_rows}
    evaluation = {row["source_bioproject_accession"] for row in evaluation_rows}
    overlap = training & evaluation
    if overlap:
        raise RuntimeError(f"Source BioProject leakage in {label}: {sorted(overlap)}")


def ensure_split_manifest(path: Path, metadata_rows: list[dict[str, object]]) -> None:
    expected = build_split_rows(metadata_rows)
    if path.is_file():
        observed = read_tsv(path)
        by_sample = {row["biosample_accession"]: row["benchmark_project_id"]
                     for row in canonical_sample_rows(observed)}
        for row in observed:
            row["benchmark_project_id"] = by_sample[row["biosample_accession"]]
        if [{key: str(value) for key, value in row.items()} for row in expected] != observed:
            raise RuntimeError(f"Existing canonical split manifest differs from current metadata: {path}")
        return
    write_tsv_immutable(path, expected)


def validate_sample_mapping(
    observed_rows: list[dict[str, object]], split_rows: list[dict[str, str]]
) -> None:
    observed = canonical_sample_rows(observed_rows)
    canonical = canonical_sample_rows(split_rows)
    if observed != canonical:
        raise RuntimeError("Observed sample/environment/project mapping differs from canonical split manifest")


def split_sample_ids(
    split_rows: list[dict[str, str]], outer_fold: int, inner_fold: int, role: str
) -> set[str]:
    ids = {
        row["biosample_accession"]
        for row in split_rows
        if int(row["outer_fold"]) == outer_fold
        and int(row["inner_fold_within_outer"]) == inner_fold
        and row["split_role"] == role
    }
    expected = 25 if role in {"outer_test", "inner_validation"} else 100
    if len(ids) != expected:
        raise RuntimeError(
            f"Canonical split outer={outer_fold} inner={inner_fold} role={role} "
            f"has {len(ids)} samples, expected {expected}"
        )
    return ids


def rows_for_ids(rows: list[dict[str, object]], ids: set[str]) -> list[dict[str, object]]:
    selected = [row for row in rows if str(row["biosample_accession"]) in ids]
    if len(selected) != len(ids):
        raise RuntimeError(f"Could not resolve all canonical split IDs: expected={len(ids)} observed={len(selected)}")
    return selected


def outer_train_ids(split_rows: list[dict[str, str]], outer_fold: int) -> set[str]:
    ids = split_sample_ids(split_rows, outer_fold, 1, "inner_train")
    ids |= split_sample_ids(split_rows, outer_fold, 1, "inner_validation")
    if len(ids) != 125:
        raise RuntimeError(f"Outer training split {outer_fold} has {len(ids)} samples, expected 125")
    return ids

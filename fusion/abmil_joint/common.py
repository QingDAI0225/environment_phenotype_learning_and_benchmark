from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ENVIRONMENTS = ["Freshwater", "Gut", "Marine", "Soil", "Wastewater"]
ENV_TO_INDEX = {name: index for index, name in enumerate(ENVIRONMENTS)}
SPECIAL_TOKENS: tuple[str, ...] = ()
TAXONOMY_INPUT_PROTOCOL = "training_vocabulary_genus_only"
PCA_CACHE_DIM = 2048


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    prevalence_min_samples: int
    pca_dim: int
    taxon_dim: int
    taxon_attention_dim: int
    taxon_attention_type: str
    read_dim: int
    read_layers: int
    read_residual: int
    read_layer_norm: int
    read_attention_dim: int
    read_attention_type: str
    fusion_head: str
    fusion_hidden_dim: int
    dropout: float
    auxiliary_loss_weight: float
    learning_rate: float
    weight_decay: float
    training_epochs: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_seed(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256("\0".join(map(str, parts)).encode()).digest()[:4], "big") & 0x7FFFFFFF


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, object]], fields: list[str] | None = None) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write empty TSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]), delimiter="\t")
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(path)


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def artifact_identity(path: Path) -> dict[str, object]:
    stat = path.stat()
    return {"sha256": sha256_file(path), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def write_completion(directory: Path, identity: dict[str, object], artifacts: list[Path]) -> None:
    base = directory.resolve()
    records = {}
    for path in artifacts:
        relative = path.resolve().relative_to(base)
        records[str(relative)] = artifact_identity(path)
    atomic_json(directory / "COMPLETE.json", {"schema_version": 1, "identity": identity, "artifacts": records})


def verify_completion(directory: Path, identity: dict[str, object] | None = None, full_hash: bool = True) -> dict[str, object]:
    complete = directory / "COMPLETE.json"
    payload = json.loads(complete.read_text())
    if identity is not None and payload["identity"] != identity:
        raise RuntimeError(f"Immutable completion identity mismatch: {directory}")
    for name, expected in payload["artifacts"].items():
        path = directory / name
        if not path.is_file():
            raise RuntimeError(f"Missing completed artifact: {path}")
        stat = path.stat()
        if stat.st_size != int(expected["size_bytes"]):
            raise RuntimeError(f"Completed artifact size mismatch: {path}")
        # Retention touches alter mtime without changing the bytes. The
        # cache-wide SHA audit is run once before any training dependency.
        if full_hash and sha256_file(path) != expected["sha256"]:
            raise RuntimeError(f"Completed artifact SHA256 mismatch: {path}")
    return payload


def load_candidates(path: Path) -> list[Candidate]:
    rows = read_tsv(path)
    fields = list(Candidate.__dataclass_fields__)
    if not rows or set(rows[0]) != set(fields):
        raise RuntimeError(f"Candidate fields mismatch in {path}")
    integer = {"prevalence_min_samples", "pca_dim", "taxon_dim", "taxon_attention_dim", "read_dim", "read_layers", "read_residual", "read_layer_norm", "read_attention_dim", "fusion_hidden_dim", "training_epochs"}
    floating = {"dropout", "auxiliary_loss_weight", "learning_rate", "weight_decay"}
    candidates = []
    for row in rows:
        values = {key: int(value) if key in integer else float(value) if key in floating else value for key, value in row.items()}
        candidate = Candidate(**values)
        if candidate.prevalence_min_samples != 1:
            raise RuntimeError(f"Fusion candidate uses prevalence filtering: {candidate}")
        if candidate.taxon_attention_type not in {"standard", "gated"} or candidate.read_attention_type not in {"standard", "gated"}:
            raise RuntimeError(f"Bad attention type: {candidate}")
        if candidate.fusion_head == "linear" and candidate.fusion_hidden_dim != 0:
            raise RuntimeError(f"Linear fusion head has hidden units: {candidate}")
        candidates.append(candidate)
    if len(candidates) != 56 or len({item.candidate_id for item in candidates}) != 56:
        raise RuntimeError("Candidate panel must contain 56 unique rows")
    if any(item.pca_dim not in {64, 128, 256, 384, 512, 768, 1024, 1536, 2048} for item in candidates):
        raise RuntimeError("Fusion candidate uses an unsupported PCA dimension")
    signatures = {
        tuple((key, value) for key, value in asdict(candidate).items() if key != "candidate_id")
        for candidate in candidates
    }
    if len(signatures) != len(candidates):
        raise RuntimeError("Fusion candidate panel contains duplicate estimator configurations")
    return candidates


def load_samples(metadata_path: Path, reports_dir: Path, packed_dir: Path) -> tuple[list[dict[str, object]], np.ndarray]:
    metadata = {row["biosample_accession"]: row for row in read_tsv(metadata_path)}
    packed_rows = read_tsv(packed_dir / "samples.tsv")
    matrix = np.load(packed_dir / "embeddings.npy", mmap_mode="r")
    if matrix.shape != (300000, 4096) or matrix.dtype != np.float32:
        raise RuntimeError(f"Unexpected packed embedding matrix: {matrix.shape}/{matrix.dtype}")
    samples = []
    for packed in packed_rows:
        sample_id = packed["biosample_accession"]
        if sample_id not in metadata:
            raise RuntimeError(f"Packed sample absent from metadata: {sample_id}")
        row = metadata[sample_id]
        for field in ("environment", "benchmark_project_id", "source_bioproject_accession", "run_accession"):
            if packed[field] != row[field]:
                raise RuntimeError(f"Packed/metadata mismatch for {sample_id}: {field}")
        report = reports_dir / "reports" / f"{sample_id}.k2000.r1.report.tsv"
        genera: dict[str, tuple[str, int]] = {}
        unclassified = root_count = None
        with report.open() as handle:
            for line_number, line in enumerate(handle, 1):
                values = line.rstrip("\n").split("\t")
                if len(values) != 6:
                    raise RuntimeError(f"Malformed report row {report}:{line_number}")
                _, clade, _, rank, taxid, name = values
                if rank == "U": unclassified = int(clade)
                elif rank == "R" and taxid == "1": root_count = int(clade)
                elif rank == "G": genera[taxid] = (name.strip(), int(clade))
        if unclassified is None or root_count is None or unclassified + root_count != 2000:
            raise RuntimeError(f"Kraken report does not account for 2000 reads: {report}")
        other = 2000 - unclassified - sum(value[1] for value in genera.values())
        if other < 0 or int(packed["row_stop"]) - int(packed["row_start"]) != 2000:
            raise RuntimeError(f"Invalid paired sample mass: {sample_id}")
        samples.append({**row, **packed, "genera": genera, "unclassified": unclassified, "other_assigned": other, "report_path": str(report)})
    if len(samples) != 150 or len({row["biosample_accession"] for row in samples}) != 150:
        raise RuntimeError(f"Expected 150 unique paired samples, saw {len(samples)}")
    return samples, matrix


def project_folds(rows: list[dict[str, object]], count: int) -> list[dict[str, str]]:
    by_environment: dict[str, set[str]] = defaultdict(set)
    for row in rows: by_environment[str(row["environment"])].add(str(row["benchmark_project_id"]))
    if set(by_environment) != set(ENVIRONMENTS) or any(len(values) != count for values in by_environment.values()):
        raise RuntimeError(f"Expected {count} projects per environment: {by_environment}")
    ordered = {environment: sorted(by_environment[environment]) for environment in ENVIRONMENTS}
    return [{environment: ordered[environment][fold] for environment in ENVIRONMENTS} for fold in range(count)]


def split_rows(rows: list[dict[str, object]], heldout: dict[str, str]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    train = [row for row in rows if row["benchmark_project_id"] != heldout[str(row["environment"])]]
    test = [row for row in rows if row["benchmark_project_id"] == heldout[str(row["environment"])]]
    for field in ("benchmark_project_id", "source_bioproject_accession", "biosample_accession"):
        overlap = {row[field] for row in train} & {row[field] for row in test}
        if overlap: raise RuntimeError(f"{field} leakage: {sorted(overlap)}")
    return train, test


def resolve_splits(rows: list[dict[str, object]], outer_fold: int) -> tuple[list, list, list[tuple[list, list]], dict]:
    outer_heldout = project_folds(rows, 6)[outer_fold - 1]
    outer_train, outer_test = split_rows(rows, outer_heldout)
    inner = [split_rows(outer_train, heldout) for heldout in project_folds(outer_train, 5)]
    if (len(outer_train), len(outer_test)) != (125, 25) or any((len(a), len(b)) != (100, 25) for a, b in inner):
        raise RuntimeError("Unexpected project-disjoint split sizes")
    return outer_train, outer_test, inner, outer_heldout


def verify_canonical_split_manifest(rows: list[dict[str, object]], path: Path) -> None:
    split_rows = read_tsv(path)
    for outer_fold in range(1, 7):
        outer_train, outer_test, inner_splits, _ = resolve_splits(rows, outer_fold)
        observed_test = {
            row["biosample_accession"] for row in split_rows
            if int(row["outer_fold"]) == outer_fold
            and int(row["inner_fold_within_outer"]) == 0
            and row["split_role"] == "outer_test"
        }
        expected_test = {str(row["biosample_accession"]) for row in outer_test}
        if observed_test != expected_test:
            raise RuntimeError(f"Canonical outer split mismatch in fold {outer_fold}")
        for inner_fold, (inner_train, inner_validation) in enumerate(inner_splits, 1):
            for role, expected_rows in (
                ("inner_train", inner_train),
                ("inner_validation", inner_validation),
            ):
                observed = {
                    row["biosample_accession"] for row in split_rows
                    if int(row["outer_fold"]) == outer_fold
                    and int(row["inner_fold_within_outer"]) == inner_fold
                    and row["split_role"] == role
                }
                expected = {str(row["biosample_accession"]) for row in expected_rows}
                if observed != expected:
                    raise RuntimeError(
                        f"Canonical {role} mismatch in outer={outer_fold}, inner={inner_fold}"
                    )


def build_vocabulary(rows: list[dict[str, object]], prevalence: int) -> tuple[list[str], dict[str, str]]:
    seen: dict[str, int] = defaultdict(int); names = {}
    for row in rows:
        for taxid, (name, count) in row["genera"].items():
            if count > 0: seen[taxid] += 1; names[taxid] = name
    retained = sorted((taxid for taxid, count in seen.items() if count >= prevalence), key=int)
    return retained, names


def make_taxonomy_bags(rows: list[dict[str, object]], vocabulary: list[str]) -> list[dict[str, object]]:
    index = {token: position for position, token in enumerate(vocabulary)}; output = []
    for row in rows:
        counts: dict[str, int] = defaultdict(int)
        for taxid, (_, count) in row["genera"].items():
            if taxid in index: counts[taxid] += count
        tokens = sorted((token for token, count in counts.items() if count > 0), key=index.__getitem__)
        expected_retained_reads = sum(int(value[1]) for taxid, value in row["genera"].items() if taxid in index)
        if sum(counts[token] for token in tokens) != expected_retained_reads or expected_retained_reads <= 0:
            raise RuntimeError(f"Retained-genus taxonomy bag mass mismatch: {row['biosample_accession']}")
        output.append({"row": row, "tokens": tokens, "ids": np.asarray([index[x] for x in tokens]), "counts": np.asarray([counts[x] for x in tokens], dtype=np.float32)})
    return output


def balanced_read_sample(matrix: np.ndarray, rows: list[dict[str, object]], cap: int, seed: int) -> np.ndarray:
    per_sample = max(1, cap // len(rows)); pieces = []
    for row in rows:
        values = matrix[int(row["row_start"]):int(row["row_stop"])]
        rng = np.random.default_rng(stable_seed(seed, row["biosample_accession"]))
        pieces.append(values[rng.choice(len(values), min(per_sample, len(values)), replace=False)])
    output = np.concatenate(pieces)
    if len(output) > cap: output = output[np.random.default_rng(seed).choice(len(output), cap, replace=False)]
    return np.asarray(output, dtype=np.float32)


def cache_dir(root: Path, outer_fold: int, split: str) -> Path:
    return root / f"outer_fold_{outer_fold:02d}" / split


def write_pca_cache(directory: Path, matrix: np.ndarray, fit_rows: list, transform_rows: list, cap: int, seed: int, identity: dict) -> None:
    if (directory / "COMPLETE.json").is_file():
        verify_completion(directory, identity, full_hash=True); return
    directory.mkdir(parents=True, exist_ok=True)
    fit = balanced_read_sample(matrix, fit_rows, cap, seed)
    scaler = StandardScaler().fit(fit)
    pca = PCA(n_components=PCA_CACHE_DIM, svd_solver="randomized", random_state=seed).fit(
        scaler.transform(fit)
    )
    temp = directory / "transformed.npy.tmp"
    output = np.lib.format.open_memmap(
        temp, mode="w+", dtype=np.float32,
        shape=(len(transform_rows), 2000, PCA_CACHE_DIM),
    )
    cache_rows = []
    for cache_index, row in enumerate(transform_rows):
        reads = matrix[int(row["row_start"]):int(row["row_stop"])]
        output[cache_index] = pca.transform(scaler.transform(reads)).astype(np.float32)
        cache_rows.append({"cache_index": cache_index, "sample_index": row["sample_index"], "biosample_accession": row["biosample_accession"]})
    output.flush(); del output; temp.replace(directory / "transformed.npy")
    write_tsv(directory / "samples.tsv", cache_rows)
    np.savez(
        directory / "pca.npz",
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,
        pca_mean=pca.mean_,
        pca_components=pca.components_,
        explained_variance_ratio=pca.explained_variance_ratio_,
    )
    write_completion(directory, identity, [directory / "transformed.npy", directory / "samples.tsv", directory / "pca.npz"])


def load_pca_cache(directory: Path) -> tuple[np.ndarray, dict[int, int], dict]:
    complete = verify_completion(directory, full_hash=False)
    matrix = np.load(directory / "transformed.npy", mmap_mode="r")
    rows = read_tsv(directory / "samples.tsv")
    if matrix.shape != (len(rows), 2000, PCA_CACHE_DIM):
        raise RuntimeError(f"PCA cache shape mismatch: {directory}")
    return matrix, {int(row["sample_index"]): int(row["cache_index"]) for row in rows}, complete


def candidate_dict(candidate: Candidate) -> dict[str, object]:
    return asdict(candidate)

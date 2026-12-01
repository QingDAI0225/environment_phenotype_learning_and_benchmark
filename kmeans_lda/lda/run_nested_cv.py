#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import platform
import warnings
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import sklearn
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from method_benchmark_common import read_tsv, write_tsv


ENV_ORDER = ["Gut", "Soil", "Marine", "Freshwater", "Wastewater"]
LABEL_TO_INDEX = {label: idx for idx, label in enumerate(ENV_ORDER)}


@dataclass(frozen=True)
class Candidate:
    codebook_size: int
    representation: str
    n_topics: int
    c_value: float

    @property
    def candidate_id(self) -> str:
        if self.representation == "hard":
            return f"k{self.codebook_size}_hard_c{self.c_value:g}"
        return f"k{self.codebook_size}_lda{self.n_topics}_c{self.c_value:g}"


@dataclass
class FoldData:
    train_rows: list[dict[str, str]]
    test_rows: list[dict[str, str]]
    train_counts: np.ndarray
    test_counts: np.ndarray


def assert_source_project_isolation(
    train_rows: list[dict[str, str]],
    evaluation_rows: list[dict[str, str]],
    label: str,
) -> None:
    train_projects = {row["source_bioproject_accession"] for row in train_rows}
    evaluation_projects = {
        row["source_bioproject_accession"] for row in evaluation_rows
    }
    overlap = sorted(train_projects & evaluation_projects)
    if overlap:
        raise RuntimeError(f"Source BioProject leakage in {label}: {overlap}")


def parse_csv_numbers(text: str, cast: type) -> list:
    values = [cast(token.strip()) for token in text.split(",") if token.strip()]
    if not values:
        raise RuntimeError(f"Empty numeric list: {text!r}")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Nested five-environment LDA diagnostic using outer-fold-safe "
            "K-means codeword abundance caches."
        )
    )
    parser.add_argument("--candidate-dir", action="append", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--topic-counts", default="8,16,32")
    parser.add_argument("--c-grid", default="0.01,0.1,1,10,100")
    parser.add_argument(
        "--representation",
        choices=("hard", "lda", "both"),
        default="both",
        help="Restrict model selection to hard codeword abundance, LDA topics, or both.",
    )
    parser.add_argument("--count-scale", type=int, default=2000)
    parser.add_argument("--lda-max-iter", type=int, default=100)
    parser.add_argument("--classifier-max-iter", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260819)
    parser.add_argument("--require-codebook-provenance", action="store_true")
    parser.add_argument("--outer-fold", type=int, action="append", default=[])
    return parser.parse_args()


def stable_seed(*parts: object) -> int:
    payload = "\0".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") & 0x7FFFFFFF


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def verify_completion(directory: Path) -> dict[str, object]:
    complete_path = directory / "COMPLETE.json"
    payload = json.loads(complete_path.read_text())
    for name, expected in payload["artifacts"].items():
        path = directory / name
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"Codebook completion mismatch: {path}")
    return payload


def cache_codebook_size(candidate_dir: Path) -> int:
    rows = read_tsv(candidate_dir / "outer_fold_1" / "cache_manifest.tsv")
    if len(rows) != 1:
        raise RuntimeError(f"Expected one cache manifest row in {candidate_dir}")
    if rows[0]["embedding_mode"] != "shift0":
        raise RuntimeError(f"LDA diagnostic requires shift0 cache: {candidate_dir}")
    if rows[0]["layer_label"] != "L20" or rows[0]["fragment_label"] != "4kb":
        raise RuntimeError(f"LDA diagnostic requires L20/4kb cache: {candidate_dir}")
    if int(rows[0]["reads_per_biosample"]) != 2000:
        raise RuntimeError(f"Expected 2,000 codewords per sample: {candidate_dir}")
    return int(rows[0]["k"])


def load_abundance(path: Path, codebook_size: int, count_scale: int) -> tuple[list[dict[str, str]], np.ndarray]:
    rows = read_tsv(path)
    cluster_fields = [f"cluster_{idx}" for idx in range(codebook_size)]
    if not rows:
        raise RuntimeError(f"Empty abundance table: {path}")
    missing = [field for field in cluster_fields if field not in rows[0]]
    if missing:
        raise RuntimeError(f"Missing codeword columns in {path}: {missing[:5]}")
    abundance = np.asarray(
        [[float(row[field]) for field in cluster_fields] for row in rows],
        dtype=np.float64,
    )
    if not np.isfinite(abundance).all() or np.any(abundance < 0.0):
        raise RuntimeError(f"Invalid codeword abundance values in {path}")
    if not np.allclose(abundance.sum(axis=1), 1.0, atol=1e-6):
        raise RuntimeError(f"Codeword abundances do not sum to one in {path}")
    counts = np.rint(abundance * count_scale).astype(np.int64)
    if not np.all(counts.sum(axis=1) == count_scale):
        raise RuntimeError(f"Rounded codeword counts do not sum to {count_scale} in {path}")
    return rows, counts


def load_inner_fold(
    candidate_dir: Path,
    outer_fold: int,
    inner_fold: int,
    codebook_size: int,
    count_scale: int,
) -> FoldData:
    fold_dir = candidate_dir / f"outer_fold_{outer_fold}" / f"inner_fold_{inner_fold}"
    verify_completion(fold_dir)
    train_rows, train_counts = load_abundance(
        fold_dir / "train_biosample_cluster_abundance.tsv",
        codebook_size,
        count_scale,
    )
    test_rows, test_counts = load_abundance(
        fold_dir / "eval_biosample_cluster_abundance.tsv",
        codebook_size,
        count_scale,
    )
    if len(train_rows) != 100 or len(test_rows) != 25:
        raise RuntimeError(
            f"Unexpected inner fold sizes for {candidate_dir} outer={outer_fold} inner={inner_fold}: "
            f"train={len(train_rows)} test={len(test_rows)}"
        )
    train_ids = {row["biosample_accession"] for row in train_rows}
    test_ids = {row["biosample_accession"] for row in test_rows}
    if train_ids & test_ids:
        raise RuntimeError(
            f"Inner train/eval overlap in {candidate_dir} outer={outer_fold} inner={inner_fold}"
        )
    assert_source_project_isolation(
        train_rows,
        test_rows,
        f"{candidate_dir} outer={outer_fold} inner={inner_fold}",
    )
    return FoldData(train_rows, test_rows, train_counts, test_counts)


def load_outer_refit(
    candidate_dir: Path, outer_fold: int, codebook_size: int, count_scale: int
) -> FoldData:
    fold_dir = candidate_dir / f"outer_fold_{outer_fold}" / "outer_refit"
    verify_completion(fold_dir)
    train_rows, train_counts = load_abundance(
        fold_dir / "train_biosample_cluster_abundance.tsv", codebook_size, count_scale
    )
    test_rows, test_counts = load_abundance(
        fold_dir / "test_biosample_cluster_abundance.tsv", codebook_size, count_scale
    )
    if len(train_rows) != 125 or len(test_rows) != 25:
        raise RuntimeError(
            f"Unexpected outer-refit sizes for {candidate_dir} fold {outer_fold}: "
            f"train={len(train_rows)} test={len(test_rows)}"
        )
    if {row["biosample_accession"] for row in train_rows} & {
        row["biosample_accession"] for row in test_rows
    }:
        raise RuntimeError(f"Outer train/test overlap in {candidate_dir} fold {outer_fold}")
    assert_source_project_isolation(
        train_rows, test_rows, f"{candidate_dir} outer={outer_fold} outer-refit"
    )
    return FoldData(train_rows, test_rows, train_counts, test_counts)


def make_inner_folds(rows: list[dict[str, str]]) -> list[tuple[np.ndarray, np.ndarray, dict[str, str]]]:
    projects_by_environment: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        projects_by_environment[row["environment"]].add(row["benchmark_project_id"])
    if set(projects_by_environment) != set(ENV_ORDER):
        raise RuntimeError(f"Unexpected environments: {sorted(projects_by_environment)}")
    project_lists = {environment: sorted(projects) for environment, projects in projects_by_environment.items()}
    bad = {environment: projects for environment, projects in project_lists.items() if len(projects) != 5}
    if bad:
        raise RuntimeError(f"Expected five inner project groups per environment: {bad}")
    folds = []
    for fold_index in range(5):
        heldout = {environment: project_lists[environment][fold_index] for environment in ENV_ORDER}
        train_indices = []
        eval_indices = []
        for index, row in enumerate(rows):
            if row["benchmark_project_id"] == heldout[row["environment"]]:
                eval_indices.append(index)
            else:
                train_indices.append(index)
        if len(train_indices) != 100 or len(eval_indices) != 25:
            raise RuntimeError(
                f"Unexpected inner fold sizes: train={len(train_indices)} eval={len(eval_indices)}"
            )
        assert_source_project_isolation(
            [rows[index] for index in train_indices],
            [rows[index] for index in eval_indices],
            f"inner fold {fold_index + 1}",
        )
        folds.append(
            (
                np.asarray(train_indices, dtype=np.int64),
                np.asarray(eval_indices, dtype=np.int64),
                heldout,
            )
        )
    return folds


def labels(rows: list[dict[str, str]]) -> np.ndarray:
    return np.asarray([LABEL_TO_INDEX[row["environment"]] for row in rows], dtype=np.int64)


def fit_representation(
    representation: str,
    n_topics: int,
    train_counts: np.ndarray,
    eval_counts: np.ndarray,
    seed: int,
    lda_max_iter: int,
) -> tuple[np.ndarray, np.ndarray, LatentDirichletAllocation | None]:
    if representation == "hard":
        denominator = train_counts.sum(axis=1, keepdims=True).clip(min=1)
        eval_denominator = eval_counts.sum(axis=1, keepdims=True).clip(min=1)
        return train_counts / denominator, eval_counts / eval_denominator, None
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        learning_method="batch",
        max_iter=lda_max_iter,
        evaluate_every=-1,
        random_state=seed,
        n_jobs=1,
    )
    train_features = lda.fit_transform(train_counts)
    eval_features = lda.transform(eval_counts)
    return train_features, eval_features, lda


def fit_classifier(
    train_features: np.ndarray,
    train_y: np.ndarray,
    c_value: float,
    max_iter: int,
) -> tuple[StandardScaler, LogisticRegression, bool]:
    scaler = StandardScaler()
    scaled = scaler.fit_transform(train_features)
    model = LogisticRegression(C=c_value, solver="lbfgs", max_iter=max_iter)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(scaled, train_y)
    converged = not any(issubclass(item.category, ConvergenceWarning) for item in caught)
    return scaler, model, converged


def metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    predictions = probabilities.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "macro_f1": float(
            f1_score(
                y_true,
                predictions,
                labels=np.arange(len(ENV_ORDER)),
                average="macro",
                zero_division=0,
            )
        ),
        "log_loss": float(log_loss(y_true, probabilities, labels=np.arange(len(ENV_ORDER)))),
    }


def candidate_panel(codebook_sizes: list[int], topic_counts: list[int], c_values: list[float]) -> list[Candidate]:
    panel = []
    for codebook_size in codebook_sizes:
        panel.extend(Candidate(codebook_size, "hard", 0, c_value) for c_value in c_values)
        panel.extend(
            Candidate(codebook_size, "lda", n_topics, c_value)
            for n_topics in topic_counts
            if n_topics <= codebook_size
            for c_value in c_values
        )
    return panel


def selection_key(row: dict[str, object]) -> tuple:
    return (
        -float(row["mean_macro_f1"]),
        float(row["mean_log_loss"]),
        int(row["codebook_size"]),
        int(row["n_topics"]),
        float(row["c_value"]),
    )


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    topic_counts = parse_csv_numbers(args.topic_counts, int)
    c_values = parse_csv_numbers(args.c_grid, float)
    outer_folds = sorted(set(args.outer_fold)) if args.outer_fold else list(range(1, 7))
    if not set(outer_folds).issubset(set(range(1, 7))):
        raise RuntimeError(f"Outer folds must be in 1..6: {outer_folds}")

    cache_dirs: dict[int, Path] = {}
    cache_identities = []
    for raw_path in args.candidate_dir:
        path = Path(raw_path).resolve()
        codebook_size = cache_codebook_size(path)
        if codebook_size in cache_dirs:
            raise RuntimeError(f"Duplicate K={codebook_size} cache directories")
        cache_dirs[codebook_size] = path
        for outer_fold in outer_folds:
            fold_path = path / f"outer_fold_{outer_fold}"
            manifest_path = fold_path / "cache_manifest.tsv"
            provenance_path = fold_path / "input_and_implementation.sha256"
            complete_path = fold_path / "COMPLETE.json"
            if args.require_codebook_provenance and not provenance_path.is_file():
                raise RuntimeError(f"Missing raw-codebook provenance: {provenance_path}")
            if not complete_path.is_file():
                raise RuntimeError(f"Missing fully nested codebook completion: {complete_path}")
            verify_completion(fold_path)
            cache_identities.append(
                {
                    "codebook_size": codebook_size,
                    "outer_fold": outer_fold,
                    "path": str(fold_path),
                    "cache_manifest_sha256": sha256_file(manifest_path),
                    "complete_sha256": sha256_file(complete_path),
                    "input_and_implementation_sha256": (
                        sha256_file(provenance_path) if provenance_path.is_file() else None
                    ),
                }
            )
    panel = candidate_panel(sorted(cache_dirs), topic_counts, c_values)
    if args.representation != "both":
        panel = [candidate for candidate in panel if candidate.representation == args.representation]
    if not panel:
        raise RuntimeError(f"No candidates remain for representation={args.representation}")

    run_manifest = {
        "schema_version": 1,
        "protocol": "raw_l2_fully_nested_codebook_inner_project_cv_lda_v3",
        "preprocessing_isolation": (
            "Every inner-fold K-means codebook is fitted only on its 100 inner-training samples. "
            "The final codebook is independently refitted on all 125 outer-training samples."
        ),
        "args": vars(args),
        "outer_folds": outer_folds,
        "candidate_panel": [asdict(candidate) | {"candidate_id": candidate.candidate_id} for candidate in panel],
        "cache_identities": cache_identities,
        "implementation": {
            "run_nested_cv.py": {
                "path": str(Path(__file__).resolve()),
                "sha256": sha256_file(Path(__file__).resolve()),
            },
            "method_benchmark_common.py": {
                "path": str((Path(__file__).resolve().parents[1] / "shared" / "method_benchmark_common.py")),
                "sha256": sha256_file(
                    Path(__file__).resolve().parents[1] / "shared" / "method_benchmark_common.py"
                ),
            },
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    atomic_json(out_dir / "run_manifest.json", run_manifest)

    inner_metric_rows: list[dict[str, object]] = []
    candidate_summary_rows: list[dict[str, object]] = []
    selected_rows: list[dict[str, object]] = []
    outer_prediction_rows: list[dict[str, object]] = []
    outer_summary_rows: list[dict[str, object]] = []

    for outer_fold in outer_folds:
        reference_outer = load_outer_refit(
            cache_dirs[min(cache_dirs)], outer_fold, min(cache_dirs), args.count_scale
        )
        reference_rows = reference_outer.train_rows
        inner_folds = make_inner_folds(reference_rows)
        rows_by_candidate: dict[str, list[dict[str, object]]] = defaultdict(list)

        for inner_fold_id, (train_idx, eval_idx, heldout) in enumerate(inner_folds, start=1):
            expected_train_ids = {reference_rows[int(index)]["biosample_accession"] for index in train_idx}
            expected_eval_ids = {reference_rows[int(index)]["biosample_accession"] for index in eval_idx}
            for codebook_size, cache_dir in sorted(cache_dirs.items()):
                data = load_inner_fold(
                    cache_dir, outer_fold, inner_fold_id, codebook_size, args.count_scale
                )
                if {row["biosample_accession"] for row in data.train_rows} != expected_train_ids:
                    raise RuntimeError(
                        f"Inner training panel mismatch for K={codebook_size}, "
                        f"outer={outer_fold}, inner={inner_fold_id}"
                    )
                if {row["biosample_accession"] for row in data.test_rows} != expected_eval_ids:
                    raise RuntimeError(
                        f"Inner validation panel mismatch for K={codebook_size}, "
                        f"outer={outer_fold}, inner={inner_fold_id}"
                    )
                train_y = labels(data.train_rows)
                eval_y = labels(data.test_rows)
                representation_specs = [("hard", 0)] + [
                    ("lda", value) for value in topic_counts if value <= codebook_size
                ]
                if args.representation != "both":
                    representation_specs = [
                        spec for spec in representation_specs if spec[0] == args.representation
                    ]
                for representation, n_topics in representation_specs:
                    train_features, eval_features, lda = fit_representation(
                        representation,
                        n_topics,
                        data.train_counts,
                        data.test_counts,
                        stable_seed(args.seed, "lda", outer_fold, inner_fold_id, codebook_size, n_topics),
                        args.lda_max_iter,
                    )
                    for c_value in c_values:
                        candidate = Candidate(codebook_size, representation, n_topics, c_value)
                        scaler, model, converged = fit_classifier(
                            train_features,
                            train_y,
                            c_value,
                            args.classifier_max_iter,
                        )
                        probabilities = model.predict_proba(scaler.transform(eval_features))
                        score = metrics(eval_y, probabilities)
                        row = {
                            "outer_fold": outer_fold,
                            "inner_fold": inner_fold_id,
                            "candidate_id": candidate.candidate_id,
                            **asdict(candidate),
                            **score,
                            "classifier_converged": int(converged),
                            "classifier_max_n_iter": int(np.max(model.n_iter_)),
                            "lda_n_iter": int(lda.n_iter_) if lda is not None else 0,
                            "lda_hit_max_iter": int(
                                lda is not None and lda.n_iter_ >= args.lda_max_iter
                            ),
                            "heldout_projects": json.dumps(heldout, sort_keys=True),
                        }
                        inner_metric_rows.append(row)
                        rows_by_candidate[candidate.candidate_id].append(row)

        fold_summaries = []
        for candidate in panel:
            rows = rows_by_candidate[candidate.candidate_id]
            if len(rows) != 5:
                raise RuntimeError(f"Expected five inner rows for {candidate.candidate_id}, fold={outer_fold}")
            summary = {
                "outer_fold": outer_fold,
                "candidate_id": candidate.candidate_id,
                **asdict(candidate),
                "mean_accuracy": float(np.mean([float(row["accuracy"]) for row in rows])),
                "mean_macro_f1": float(np.mean([float(row["macro_f1"]) for row in rows])),
                "min_macro_f1": float(np.min([float(row["macro_f1"]) for row in rows])),
                "sd_macro_f1": float(np.std([float(row["macro_f1"]) for row in rows], ddof=1)),
                "mean_log_loss": float(np.mean([float(row["log_loss"]) for row in rows])),
                "all_classifier_fits_converged": int(all(int(row["classifier_converged"]) for row in rows)),
                "n_lda_fits_hit_max_iter": int(sum(
                    int(row["lda_hit_max_iter"]) for row in rows
                )),
                "any_lda_fit_hit_max_iter": int(any(
                    int(row["lda_hit_max_iter"]) for row in rows
                )),
            }
            fold_summaries.append(summary)
            candidate_summary_rows.append(summary)
        selected = sorted(fold_summaries, key=selection_key)[0]
        selected_rows.append(selected)

        selected_candidate = Candidate(
            int(selected["codebook_size"]),
            str(selected["representation"]),
            int(selected["n_topics"]),
            float(selected["c_value"]),
        )
        selected_data = load_outer_refit(
            cache_dirs[selected_candidate.codebook_size],
            outer_fold,
            selected_candidate.codebook_size,
            args.count_scale,
        )
        train_y = labels(selected_data.train_rows)
        test_y = labels(selected_data.test_rows)
        train_features, test_features, lda = fit_representation(
            selected_candidate.representation,
            selected_candidate.n_topics,
            selected_data.train_counts,
            selected_data.test_counts,
            stable_seed(
                args.seed,
                "outer_refit",
                outer_fold,
                selected_candidate.codebook_size,
                selected_candidate.n_topics,
            ),
            args.lda_max_iter,
        )
        scaler, model, converged = fit_classifier(
            train_features,
            train_y,
            selected_candidate.c_value,
            args.classifier_max_iter,
        )
        probabilities = model.predict_proba(scaler.transform(test_features))
        fold_score = metrics(test_y, probabilities)
        outer_summary_rows.append(
            {
                "outer_fold": outer_fold,
                "selected_candidate_id": selected_candidate.candidate_id,
                **asdict(selected_candidate),
                **fold_score,
                "classifier_converged": int(converged),
                "classifier_max_n_iter": int(np.max(model.n_iter_)),
                "lda_n_iter": int(lda.n_iter_) if lda is not None else 0,
                "lda_hit_max_iter": int(
                    lda is not None and lda.n_iter_ >= args.lda_max_iter
                ),
                "n_test_samples": len(test_y),
            }
        )
        predictions = probabilities.argmax(axis=1)
        for row, true_index, prediction, probability_row in zip(
            selected_data.test_rows,
            test_y.tolist(),
            predictions.tolist(),
            probabilities.tolist(),
            strict=True,
        ):
            output = {
                "outer_fold": outer_fold,
                "selected_candidate_id": selected_candidate.candidate_id,
                "environment": ENV_ORDER[true_index],
                "predicted_environment": ENV_ORDER[prediction],
                "benchmark_project_id": row["benchmark_project_id"],
                "source_bioproject_accession": row["source_bioproject_accession"],
                "biosample_accession": row["biosample_accession"],
                "run_accession": row["run_accession"],
            }
            output.update({f"probability_{label}": probability_row[idx] for idx, label in enumerate(ENV_ORDER)})
            outer_prediction_rows.append(output)

    metric_fields = [
        "outer_fold",
        "inner_fold",
        "candidate_id",
        "codebook_size",
        "representation",
        "n_topics",
        "c_value",
        "accuracy",
        "macro_f1",
        "log_loss",
        "classifier_converged",
        "classifier_max_n_iter",
        "lda_n_iter",
        "lda_hit_max_iter",
        "heldout_projects",
    ]
    write_tsv(out_dir / "inner_fold_metrics.tsv", inner_metric_rows, metric_fields)
    summary_fields = [
        "outer_fold",
        "candidate_id",
        "codebook_size",
        "representation",
        "n_topics",
        "c_value",
        "mean_accuracy",
        "mean_macro_f1",
        "min_macro_f1",
        "sd_macro_f1",
        "mean_log_loss",
        "all_classifier_fits_converged",
        "n_lda_fits_hit_max_iter",
        "any_lda_fit_hit_max_iter",
    ]
    write_tsv(out_dir / "candidate_summary.tsv", candidate_summary_rows, summary_fields)
    write_tsv(out_dir / "selected_candidates.tsv", selected_rows, summary_fields)
    prediction_fields = [
        "outer_fold",
        "selected_candidate_id",
        "environment",
        "predicted_environment",
        "benchmark_project_id",
        "source_bioproject_accession",
        "biosample_accession",
        "run_accession",
    ] + [f"probability_{label}" for label in ENV_ORDER]
    write_tsv(out_dir / "outer_predictions.tsv", outer_prediction_rows, prediction_fields)
    outer_summary_fields = [
        "outer_fold",
        "selected_candidate_id",
        "codebook_size",
        "representation",
        "n_topics",
        "c_value",
        "accuracy",
        "macro_f1",
        "log_loss",
        "classifier_converged",
        "classifier_max_n_iter",
        "lda_n_iter",
        "lda_hit_max_iter",
        "n_test_samples",
    ]
    write_tsv(out_dir / "outer_fold_summary.tsv", outer_summary_rows, outer_summary_fields)

    all_true = np.asarray([LABEL_TO_INDEX[row["environment"]] for row in outer_prediction_rows], dtype=np.int64)
    all_probabilities = np.asarray(
        [[float(row[f"probability_{label}"]) for label in ENV_ORDER] for row in outer_prediction_rows],
        dtype=np.float64,
    )
    aggregate = metrics(all_true, all_probabilities)
    aggregate.update(
        {
            "n_outer_folds": len(outer_folds),
            "n_test_samples": len(outer_prediction_rows),
            "selection_protocol": "per_outer_fold_five_project_heldout_inner_cv",
            "codebook_protocol": "fully_nested_inner_training_only_kmeans_then_outer_train_refit",
        }
    )
    atomic_json(out_dir / "environment_prediction_summary.json", aggregate)
    print(json.dumps(aggregate, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from common import ENVIRONMENTS, ENV_TO_INDEX, prediction_rows, read_tsv, sha256_file, stable_seed, write_json, write_tsv  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("kmeans_xgb", "kmeans_lda", "gmm_soft_assignment"), required=True)
    parser.add_argument("--task-manifest", type=Path, required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--core-packed", type=Path, required=True)
    parser.add_argument("--panel-packed", type=Path, required=True)
    parser.add_argument("--pca-cache", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    return parser.parse_args()


def task_row(path: Path, task_id: int) -> dict[str, str]:
    matches = [row for row in read_tsv(path) if int(row["task_id"]) == task_id]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one task {task_id}, observed {len(matches)}")
    return matches[0]


def load_packed(directory: Path) -> tuple[np.ndarray, list[dict[str, str]]]:
    matrix = np.load(directory / "embeddings.npy", mmap_mode="r")
    rows = read_tsv(directory / "samples.tsv")
    if matrix.shape[0] == len(rows) * 2000:
        matrix = matrix.reshape(len(rows), 2000, matrix.shape[-1])
    if matrix.shape[:2] != (len(rows), 2000):
        raise RuntimeError(f"Unexpected packed shape: {matrix.shape}, samples={len(rows)}")
    return matrix, rows


def balanced_fit_rows(matrix: np.ndarray, cap: int, seed: int) -> np.ndarray:
    per_sample = max(1, cap // matrix.shape[0])
    pieces = []
    for index, values in enumerate(matrix):
        rng = np.random.default_rng(stable_seed(seed, index))
        chosen = rng.choice(values.shape[0], min(per_sample, values.shape[0]), replace=False)
        pieces.append(np.asarray(values[chosen]))
    return np.concatenate(pieces)[:cap]


def cluster_p95(model: MiniBatchKMeans, matrix: np.ndarray) -> np.ndarray:
    observed = [[] for _ in range(model.n_clusters)]
    for values in matrix:
        values = np.asarray(values)
        assignments = model.predict(values)
        distances = np.linalg.norm(values - model.cluster_centers_[assignments], axis=1)
        for cluster in range(model.n_clusters):
            observed[cluster].extend(distances[assignments == cluster].tolist())
    return np.asarray([
        np.quantile(values, 0.95) if values else 0.0 for values in observed
    ])


def kmeans_features(
    model: MiniBatchKMeans, matrix: np.ndarray, family: str, training_p95: np.ndarray
) -> np.ndarray:
    rows = []
    for values in matrix:
        values = np.asarray(values)
        assignments = model.predict(values)
        counts = np.bincount(assignments, minlength=model.n_clusters).astype(np.float64)
        abundance = counts / counts.sum()
        if family == "abundance":
            rows.append(abundance)
            continue
        distances = np.linalg.norm(values - model.cluster_centers_[assignments], axis=1)
        mean = np.zeros(model.n_clusters); sd = np.zeros(model.n_clusters); high = np.zeros(model.n_clusters)
        for cluster in range(model.n_clusters):
            observed = distances[assignments == cluster]
            if observed.size:
                mean[cluster] = observed.mean()
                sd[cluster] = observed.std(ddof=1) if observed.size > 1 else 0.0
                high[cluster] = np.mean(observed > training_p95[cluster])
        rows.append(np.concatenate((abundance, mean, sd, high)))
    return np.asarray(rows)


def run_kmeans_xgb(task: dict[str, str], core: np.ndarray, panel: np.ndarray) -> tuple[np.ndarray, object]:
    from xgboost import XGBClassifier
    candidate = json.loads(task["candidate_json"])
    seed = 20260505 + int(task["source_outer_fold"]) + 10000 * (int(task["seed_index"]) - 1)
    classifier_seed = 20260629 + 1000 + int(task["source_outer_fold"]) + 10000 * (int(task["seed_index"]) - 1)
    model_k = MiniBatchKMeans(n_clusters=int(candidate["k"]), random_state=seed, batch_size=8192,
                              n_init=10, max_iter=300, reassignment_ratio=0.01)
    model_k.fit(np.asarray(core).reshape(-1, core.shape[-1]))
    training_p95 = cluster_p95(model_k, core)
    train_x = kmeans_features(model_k, core, candidate["candidate_family"], training_p95)
    panel_x = kmeans_features(model_k, panel, candidate["candidate_family"], training_p95)
    scaler = StandardScaler().fit(train_x)
    train_x = scaler.transform(train_x)
    panel_x = scaler.transform(panel_x)
    labels = np.repeat(np.arange(5), 30)
    model = XGBClassifier(
        objective="multi:softprob", num_class=5, eval_metric="mlogloss", tree_method="hist", n_jobs=8,
        random_state=classifier_seed, n_estimators=int(candidate["n_estimators"]), max_depth=int(candidate["max_depth"]),
        learning_rate=float(candidate["learning_rate"]), subsample=float(candidate["subsample"]),
        colsample_bytree=float(candidate["colsample_bytree"]), min_child_weight=float(candidate["min_child_weight"]),
        reg_lambda=float(candidate["reg_lambda"]), reg_alpha=float(candidate["reg_alpha"]), gamma=float(candidate["gamma"]),
    )
    model.fit(train_x, labels)
    return model.predict_proba(panel_x), {
        "codebook": model_k, "training_cluster_p95": training_p95,
        "feature_scaler": scaler, "classifier": model, "candidate": candidate,
    }


def memberships(model: object, matrix: np.ndarray) -> np.ndarray:
    return np.vstack([model.predict_proba(np.asarray(values)).mean(axis=0) for values in matrix])


def fit_anchor_classifier(
    train_membership: np.ndarray, labels: np.ndarray, candidate: dict[str, object], seed: int
) -> tuple[StandardScaler | None, object]:
    transform_name = str(candidate["composition_transform"])
    train_x = train_membership / train_membership.sum(axis=1, keepdims=True)
    if transform_name == "clr_standard":
        train_x = np.log(train_x + 1e-6)
        train_x -= train_x.mean(axis=1, keepdims=True)
    scaler = None
    if transform_name in {"standard", "clr_standard"}:
        scaler = StandardScaler().fit(train_x)
        train_x = scaler.transform(train_x)
    classifier_type = str(candidate["classifier_type"])
    if classifier_type == "shrinkage_lda":
        classifier = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    elif classifier_type == "logistic_elasticnet":
        classifier = LogisticRegression(
            C=float(candidate["c_value"]), solver="saga", penalty="elasticnet",
            l1_ratio=float(candidate["l1_ratio"]), max_iter=10000, random_state=seed,
        )
    elif classifier_type == "logistic_l2":
        classifier = LogisticRegression(C=float(candidate["c_value"]), solver="lbfgs", max_iter=10000)
    else:
        raise RuntimeError(f"Unknown anchor classifier: {classifier_type}")
    classifier.fit(train_x, labels)
    return scaler, classifier


def anchor_features(values: np.ndarray, candidate: dict[str, object], scaler: StandardScaler | None) -> np.ndarray:
    output = values / values.sum(axis=1, keepdims=True)
    if str(candidate["composition_transform"]) == "clr_standard":
        output = np.log(output + 1e-6)
        output -= output.mean(axis=1, keepdims=True)
    return scaler.transform(output) if scaler is not None else output


def run_anchor(task: dict[str, str], pca_cache: Path) -> tuple[np.ndarray, object]:
    candidate_raw = json.loads(task["candidate_json"])
    dim = int(candidate_raw["pca_dim"])
    core = np.load(pca_cache / f"pca_{dim}" / "core.npy", mmap_mode="r")
    panel = np.load(pca_cache / f"pca_{dim}" / "panel.npy", mmap_mode="r")
    seed = stable_seed("fullcore_gmm_anchor", task["source_outer_fold"], task["seed"])
    fit = balanced_fit_rows(core, 100000, seed)
    gmm = GaussianMixture(n_components=int(candidate_raw["n_anchors"]), covariance_type="diag",
                          reg_covar=1e-6, max_iter=500, n_init=1, random_state=seed).fit(fit)
    if not gmm.converged_:
        raise RuntimeError("Full-core GMM did not converge")
    train_membership = memberships(gmm, core)
    panel_membership = memberships(gmm, panel)
    scaler, classifier = fit_anchor_classifier(
        train_membership, np.repeat(np.arange(5), 30), candidate_raw, seed
    )
    probabilities = classifier.predict_proba(anchor_features(panel_membership, candidate_raw, scaler))
    return probabilities, {
        "gmm": gmm, "composition_scaler": scaler, "classifier": classifier,
        "candidate": candidate_raw, "seed": seed,
    }


def run_lda(task: dict[str, str], core: np.ndarray, panel: np.ndarray) -> tuple[np.ndarray, object]:
    candidate = json.loads(task["candidate_json"])
    k = int(candidate["codebook_size"])
    codebook_rep = (int(task["seed_index"]) - 1) // 3 + 1
    lda_rep = (int(task["seed_index"]) - 1) % 3 + 1
    codebook_seed = stable_seed(20260819 + 1000 * codebook_rep, "fullcore_refit", task["source_outer_fold"], k)
    codebook = MiniBatchKMeans(n_clusters=k, random_state=codebook_seed, batch_size=8192,
                               n_init=10, max_iter=300, reassignment_ratio=0.01)
    codebook.fit(np.asarray(core).reshape(-1, core.shape[-1]))
    def counts(matrix: np.ndarray) -> np.ndarray:
        return np.vstack([np.bincount(codebook.predict(np.asarray(values)), minlength=k) for values in matrix])
    train_counts = counts(core); panel_counts = counts(panel)
    lda_seed = stable_seed(20260819 + 100000 + 1000 * lda_rep, "lda", "fullcore_refit", task["source_outer_fold"], k, candidate["n_topics"])
    lda = LatentDirichletAllocation(n_components=int(candidate["n_topics"]), learning_method="batch",
                                    max_iter=100, evaluate_every=-1, random_state=lda_seed, n_jobs=1)
    train_x = lda.fit_transform(train_counts); panel_x = lda.transform(panel_counts)
    scaler = StandardScaler().fit(train_x)
    classifier = LogisticRegression(C=float(candidate["c_value"]), solver="lbfgs", max_iter=10000)
    classifier.fit(scaler.transform(train_x), np.repeat(np.arange(5), 30))
    return classifier.predict_proba(scaler.transform(panel_x)), {
        "codebook": codebook, "lda": lda, "feature_scaler": scaler,
        "classifier": classifier, "candidate": candidate,
    }


def main() -> None:
    args = parse_args(); task = task_row(args.task_manifest, args.task_id)
    if task["method"] != args.method:
        raise RuntimeError("Task method mismatch")
    core, core_rows = load_packed(args.core_packed); panel, panel_rows = load_packed(args.panel_packed)
    if [row["environment"] for row in core_rows] != [ENVIRONMENTS[index // 30] for index in range(150)]:
        raise RuntimeError("Core packed order is not the expected balanced environment order")
    if args.method == "kmeans_xgb": probabilities, fitted = run_kmeans_xgb(task, core, panel)
    elif args.method == "kmeans_lda": probabilities, fitted = run_lda(task, core, panel)
    else: probabilities, fitted = run_anchor(task, args.pca_cache)
    out = args.out_root / args.method / "members" / f"member_{task['member_id']}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "model.pkl").open("wb") as handle:
        pickle.dump(fitted, handle)
    write_tsv(out / "predictions.tsv", prediction_rows(panel_rows, probabilities))
    write_json(out / "COMPLETE.json", {
        "schema_version": 1, "task": task, "implementation_sha256": sha256_file(Path(__file__)),
        "model_sha256": sha256_file(out / "model.pkl"),
        "predictions_sha256": sha256_file(out / "predictions.tsv"), "n_core_training_samples": 150,
    })


if __name__ == "__main__":
    main()

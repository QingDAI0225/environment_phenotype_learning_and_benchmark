"""Training-only scaling and nested L2 multinomial logistic probes."""
from __future__ import annotations
import hashlib,json,warnings
from collections import defaultdict
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from planner import ENV_ORDER
C_GRID=(1e-6,1e-5,1e-4,.001,.01,.1,1.,10.,100.,1000.,10000.)
MAX_ITER = 20000
FIT_DIAGNOSTICS = []
FIT_CONTEXT = {}

def verify_disjoint(left: list[dict[str, str]], right: list[dict[str, str]], label: str) -> None:
    for field in ("source_bioproject_accession", "biosample_accession"):
        if {row[field] for row in left} & {row[field] for row in right}:
            raise RuntimeError(f"{label}: {field} leakage")

def balance(rows: list[dict[str, str]], tag: str) -> list[dict[str, str]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["environment"]].append(row)
    if len(grouped) < 3:
        raise RuntimeError(f"{tag}: fewer than three environments")
    size = min(map(len, grouped.values()))
    if size < 3:
        raise RuntimeError(f"{tag}: fewer than three reads per environment")
    chosen = []
    for env in sorted(grouped, key=ENV_ORDER.index):
        ordered = sorted(grouped[env], key=lambda row: hashlib.sha256(
            f"1729|{tag}|{row['biosample_accession']}|{row['read_id']}".encode()).digest())
        chosen.extend(ordered[:size])
    return chosen

def fit_predict(matrix: np.ndarray, train: list[dict[str, str]], test: list[dict[str, str]], c: float,
                labels: list[str], permuted_training_labels: np.ndarray | None = None,
                shuffle_embedding: bool = False, seed: int = 0) -> tuple[np.ndarray, np.ndarray, int]:
    xtr = np.asarray(matrix[[int(row["feature_row"]) for row in train]])
    xte = np.asarray(matrix[[int(row["feature_row"]) for row in test]])
    scaler = StandardScaler()
    xtr = scaler.fit_transform(xtr)
    xte = scaler.transform(xte)
    if shuffle_embedding:
        rng = np.random.default_rng(seed)
        xtr = xtr[rng.permutation(len(xtr))]
        xte = xte[rng.permutation(len(xte))]
    ytr = np.asarray([row["environment"] for row in train]) if permuted_training_labels is None else permuted_training_labels
    if set(ytr) != set(labels):
        raise RuntimeError("Training labels lost an environment")
    attempts = []
    for dtype in (None, np.float64):
        if dtype is not None:
            # Preserve every standardized feature value; increase only the
            # arithmetic precision of the optimizer and its predictions.
            xtr = xtr.astype(dtype)
            xte = xte.astype(dtype)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model = LogisticRegression(C=c, solver="lbfgs", max_iter=MAX_ITER,
                                       class_weight="balanced", random_state=1729).fit(xtr, ytr)
        messages = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
        attempts.append(dict(dtype=str(xtr.dtype), n_iter=list(map(int, model.n_iter_)), warnings=messages))
        if not messages:
            break
    convergence = len(messages)
    FIT_DIAGNOSTICS.append(dict(**FIT_CONTEXT, C=float(c), n_train=len(train), n_test=len(test),
                                max_iter=MAX_ITER, n_iter=list(map(int, model.n_iter_)),
                                warnings=messages, attempts=attempts,
                                train_feature_rows=[int(r['feature_row']) for r in train],
                                test_feature_rows=[int(r['feature_row']) for r in test]))
    probs = model.predict_proba(xte)
    aligned = np.zeros((len(test), len(labels)))
    for index, label in enumerate(labels):
        aligned[:, index] = probs[:, list(model.classes_).index(label)]
    return model.predict(xte), aligned, convergence

def score(test: list[dict[str, str]], predicted: np.ndarray, labels: list[str]) -> tuple[float, float]:
    truth = [row["environment"] for row in test]
    return (float(balanced_accuracy_score(truth, predicted)),
            float(f1_score(truth, predicted, labels=labels, average="macro", zero_division=0)))

def tune(matrix: np.ndarray, inner: dict[int, dict[str, list[dict[str, str]]]], labels: list[str],
         tag: str) -> tuple[float, list[dict[str, object]], int]:
    trials = []
    warnings_total = 0
    for c in C_GRID:
        values = []
        for inner_index, roles in sorted(inner.items()):
            train = balance(roles["train"], f"{tag}|{inner_index}|train")
            valid = balance(roles["validation"], f"{tag}|{inner_index}|validation")
            verify_disjoint(train, valid, f"{tag}|inner{inner_index}")
            prediction, _, convergence = fit_predict(matrix, train, valid, c, labels)
            warnings_total += convergence
            values.append(score(valid, prediction, labels)[0])
        trials.append({"C": c, "mean_inner_balanced_accuracy": float(np.mean(values)),
                       "inner_scores": json.dumps(values, separators=(",", ":"))})
    selected = min(trials, key=lambda row: (-row["mean_inner_balanced_accuracy"], row["C"]))
    return float(selected["C"]), trials, warnings_total

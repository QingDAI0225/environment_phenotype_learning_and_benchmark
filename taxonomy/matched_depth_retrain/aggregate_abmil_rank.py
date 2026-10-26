#!/usr/bin/env python3
"""Score ten matched-depth ABMIL fits per rank and reuse its accepted 2000-read OOF endpoint."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import t
from sklearn.metrics import f1_score

PROJECT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[4])))
ANALYSES = PROJECT / "embedding_results/method_benchmark_data_20260503/analyses"
RESULTS = ANALYSES / "taxonomy_training_matched_fullpluspfp_v1/results/taxonomy_abmil"
PINNED = ANALYSES / "taxonomy_pinned_kraken_reproduction_v1/abmil"
SUBSETS = ANALYSES / "abmil_reconstructed_index_parity_v1/frozen_inputs/subsets_nine.tsv"
DEPTHS = (5, 10, 20, 50, 100, 300, 500, 1000, 1500)
CLASSES = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def score(rows: dict[str, dict[str, str]]) -> float:
    if len(rows) != 150:
        raise RuntimeError(f"Expected 150 unique OOF BioSamples, found {len(rows)}")
    ordered = [rows[sample] for sample in sorted(rows)]
    y = np.asarray([CLASSES.index(row["true_label"]) for row in ordered])
    probabilities = np.asarray([[float(row[f"prob_{label}"]) for label in CLASSES] for row in ordered])
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0) or not np.allclose(
        probabilities.sum(axis=1), 1, atol=1e-4
    ):
        raise RuntimeError("Invalid OOF probabilities")
    if any(row["predicted_label"] != CLASSES[int(pred)]
           for row, pred in zip(ordered, probabilities.argmax(axis=1), strict=True)):
        raise RuntimeError("Prediction label/probability disagreement")
    return float(f1_score(y, probabilities.argmax(axis=1), labels=np.arange(5), average="macro", zero_division=0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", choices=("genus", "species"), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    method = f"taxonomy_abmil_{args.rank}"
    frozen_sha = sha(SUBSETS)
    all_scores: list[dict] = []
    identities: dict[str, str] = {}
    for depth in DEPTHS:
        for train_rep in range(1, 11):
            by_test_rep: dict[int, dict[str, dict[str, str]]] = {rep: {} for rep in range(1, 11)}
            for fold in range(1, 7):
                directory = (RESULTS / args.rank / f"depth_{depth:04d}" /
                             f"train_rep_{train_rep:02d}" / f"outer_fold_{fold:02d}")
                marker = directory / "COMPLETE.json"
                done = json.loads(marker.read_text())
                identity = done["identity"]
                if (identity["rank"] != args.rank or identity["depth"] != depth or
                    identity["outer_fold"] != fold or identity["training_replicate"] != train_rep or
                    identity["primary_trials"] != 28 or not identity["align_main"] or
                    identity["test_replicates"] != list(range(1, 11)) or
                    frozen_sha not in identity["inputs"].values()):
                    raise RuntimeError(f"Wrong matched-depth protocol: {directory}")
                predictions = directory / "outer_predictions.tsv"
                if sha(predictions) != done["artifacts"]["outer_predictions.tsv"]:
                    raise RuntimeError(f"Changed OOF predictions: {predictions}")
                identities[str(marker)] = sha(marker)
                local = read(predictions)
                if len(local) != 250:
                    raise RuntimeError(f"Expected 25 held-out BioSamples x 10 subsets: {predictions}")
                for row in local:
                    rep = int(row["replicate"])
                    sample = row["sample_id"]
                    if (int(row["outer_fold"]) != fold or int(row["depth"]) != depth or
                        sample in by_test_rep[rep]):
                        raise RuntimeError(f"Invalid or duplicate OOF row: {predictions}/{sample}")
                    by_test_rep[rep][sample] = row
            for test_rep, panel in by_test_rep.items():
                all_scores.append({"method": method, "depth": depth, "train_replicate": train_rep,
                                   "test_replicate": test_rep, "macro_f1": score(panel), "n_samples": 150})
    endpoint: dict[str, dict[str, str]] = {}
    for fold in range(1, 7):
        path = PINNED / args.rank / f"outer_fold_{fold:02d}/outer_ensemble_predictions.tsv"
        identities[str(path)] = sha(path)
        for row in read(path):
            sample = row["sample_id"]
            if sample in endpoint:
                raise RuntimeError(f"Duplicate 2000-read BioSample: {sample}")
            endpoint[sample] = row
    all_scores.append({"method": method, "depth": 2000, "train_replicate": 1,
                       "test_replicate": 1, "macro_f1": score(endpoint), "n_samples": 150})
    summary = []
    for depth in (*DEPTHS, 2000):
        selected = [row for row in all_scores if row["depth"] == depth]
        n_train = 1 if depth == 2000 else 10
        n_test = 1 if depth == 2000 else 10
        grid = np.full((n_train, n_test), np.nan)
        for row in selected:
            grid[row["train_replicate"] - 1, row["test_replicate"] - 1] = row["macro_f1"]
        if len(selected) != n_train * n_test or not np.isfinite(grid).all():
            raise RuntimeError(f"Incomplete ten-model score grid at depth {depth}")
        model_means = grid.mean(axis=1)
        mean = float(model_means.mean())
        if depth == 2000:
            sd = ci_low = ci_high = t_low = t_high = None
            draws = 0
        else:
            sd = float(model_means.std(ddof=1))
            half = float(t.ppf(.975, 9) * sd / np.sqrt(10))
            t_low, t_high = mean - half, mean + half
            bootstrap_method = "taxonomy_abmil" if args.rank == "species" else method
            seed = int.from_bytes(hashlib.sha256(f"{bootstrap_method}:{depth}:two_way_bootstrap".encode()).digest()[:8], "big")
            rng = np.random.default_rng(seed)
            train_draw = rng.integers(0, 10, size=(20000, 10))
            test_draw = rng.integers(0, 10, size=(20000, 10))
            bootstrap = grid[train_draw[:, :, None], test_draw[:, None, :]].mean(axis=(1, 2))
            ci_low, ci_high = (float(value) for value in np.quantile(bootstrap, (.025, .975)))
            draws = 20000
        summary.append({"method": method, "depth": depth, "mean_macro_f1": mean,
                        "model_mean_sd": sd, "ci95_low": ci_low, "ci95_high": ci_high,
                        "model_mean_t_ci95_low": t_low, "model_mean_t_ci95_high": t_high,
                        "n_train_models": n_train, "n_test_subsets_per_model": n_test,
                        "bootstrap_draws": draws})
    target = args.out_dir / method
    write(target / "all_scores.tsv", all_scores)
    write(target / "summary.tsv", summary)
    (target / "COMPLETE.json").write_text(json.dumps({
        "method": method, "rank": args.rank, "protocol": "10 training fits x 10 test subsets below 2000; pinned unique OOF endpoint at 2000",
        "shared_subset_sha256": frozen_sha, "source_sha256": identities,
        "all_scores_sha256": sha(target / "all_scores.tsv"), "summary_sha256": sha(target / "summary.tsv"),
        "script_sha256": sha(Path(__file__)), "n_scores": len(all_scores),
    }, indent=2, sort_keys=True) + "\n")
    print(f"[COMPLETE] {target}: {len(all_scores)} scores, {len(summary)} depths")


if __name__ == "__main__":
    main()

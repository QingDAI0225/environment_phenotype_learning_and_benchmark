"""Collect the held-out taxonomy predictions used in Table 1."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from summarize_ont_benchmark import CLASSES, read_tsv, write_tsv

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = Path(os.environ.get("BENCHMARK_WORKSPACE") or os.environ.get("PROJECT_ROOT") or REPO)
ROOT = WORKSPACE / "embedding_results/method_benchmark_data_20260503/analyses/ont_taxonomy_full_depth"
RANKS = ("family", "genus", "species")


def fold_path(root, method, rank, fold):
    if method == "abmil":
        return root / "abmil" / rank / f"outer_fold_{fold:02d}/outer_ensemble_predictions.tsv"
    return (root / "elastic_net" / f"{rank}_level/environment_prediction"
            / "multinomial_elastic_net_nested_outerfold" / f"fold_{fold}_selected_prediction_probabilities.tsv")


def collect(root, method, rank, expected, saved=None):
    merged = {}
    folds = {i: fold_path(root, method, rank, i) for i in range(1, 7)}
    missing = [i for i, path in folds.items() if not path.is_file()]
    if len(missing) == len(folds) and saved is not None and saved.is_file():
        sources = [(None, saved)]
    elif missing:
        raise ValueError(f"{method} {rank}: missing outer folds {missing} in {root}")
    else:
        sources = folds.items()
    for source_fold, path in sources:
        for row in read_tsv(path):
            fold = int(row["fold"]) if source_fold is None else source_fold
            sample = row.get("sample_id") or row["biosample_accession"]
            if sample in merged or expected.get(sample) != (fold, row["true_label"]):
                raise ValueError(f"Duplicate or incorrect held-out sample: {sample} in {path}")
            probs = np.array([float(row[f"prob_{label}"]) for label in CLASSES])
            pred = row.get("predicted_label") or row["top1_label"]
            if (not np.isfinite(probs).all() or (probs < 0).any() or not np.isclose(probs.sum(), 1, atol=1e-4)
                    or pred != CLASSES[probs.argmax()]):
                raise ValueError(f"Invalid probabilities or prediction for {sample} in {path}")
            merged[sample] = {"fold": fold, "biosample_accession": sample, "true_label": row["true_label"],
                              "predicted_label": pred, **dict(zip((f"prob_{c}" for c in CLASSES), probs))}
    if merged.keys() != expected.keys():
        raise ValueError(f"Missing held-out samples for {method} {rank}: {sorted(expected.keys() - merged.keys())}")
    return [merged[sample] for sample in sorted(merged)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--allow-pooled", "--allow-saved-folds", action="store_true",
                        help="Use a complete pooled table when no individual fold files exist for that method and rank.")
    args = parser.parse_args()
    expected = {r["biosample_accession"]: (int(r["outer_fold"]), r["environment"])
                for r in read_tsv(REPO / "metadata/core_project_nested_splits.tsv") if r["split_role"] == "outer_test"}
    dest = args.output_dir or args.root / "performance"
    with TemporaryDirectory() as tmp:
        updates = {}
        for method in ("elastic_net", "abmil"):
            for rank in RANKS:
                target = dest / f"{method}_{rank}_oof_predictions.tsv"
                rows = collect(args.root, method, rank, expected, target if args.allow_pooled else None)
                staged = Path(tmp) / target.name
                write_tsv(staged, rows)
                data = staged.read_bytes()
                if not target.is_file() or target.read_bytes() != data:
                    updates[target] = data
    if updates:
        dest.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest) as tmp:
            for target, data in updates.items():
                staged = Path(tmp) / target.name
                staged.write_bytes(data)
                staged.replace(target)
    print(f"Updated {len(updates)} of 6 taxonomy tables covering {len(expected)} held-out samples each in {dest}")


if __name__ == "__main__":
    main()

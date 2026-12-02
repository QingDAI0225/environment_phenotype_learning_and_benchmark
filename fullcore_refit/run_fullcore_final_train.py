#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from method_benchmark_common import load_core_rows, read_tsv, write_tsv
from common import sha256_file, write_json

ENV_ORDER = ["Gut", "Soil", "Marine", "Freshwater", "Wastewater"]


def read_single_row(path: Path) -> dict[str, str]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if len(rows) != 1:
        raise RuntimeError(f"expected exactly one row in {path}, saw {len(rows)}")
    return rows[0]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run-index", required=True)
    p.add_argument("--summary-root", required=True)
    p.add_argument("--selected-trial", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model-type", required=True, choices=["xgboost", "elastic_net"])
    p.add_argument("--rank-level", required=True, choices=["family", "genus", "species"])
    p.add_argument("--seed", type=int, default=20260701)
    p.add_argument("--xgb-n-jobs", type=int, default=8)
    p.add_argument("--max-iter", type=int, default=8000)
    p.add_argument("--prevalence-min-samples", type=int, default=3)
    p.add_argument("--pseudo-count", type=float, default=1e-3)
    p.add_argument("--transform", choices=["raw", "log1p", "clr"], default="clr")
    return p.parse_args()


def load_rank_counts(summary_root: Path, rank_level: str) -> dict[str, dict[str, int]]:
    rows = read_tsv(summary_root / f"{rank_level}_level_long.tsv")
    counts: dict[str, dict[str, int]] = defaultdict(dict)
    for row in rows:
        counts[row["biosample_accession"]][row["taxon_name"]] = int(row["read_count"])
    return counts


def build_relative_abundance_matrix(sample_rows, counts_by_biosample, train_taxa):
    known_taxa = set(train_taxa)
    taxon_to_col = {taxon: idx for idx, taxon in enumerate(train_taxa)}
    x = np.zeros((len(sample_rows), len(train_taxa)), dtype=np.float64)
    for row_idx, row in enumerate(sample_rows):
        taxon_counts = counts_by_biosample[row["biosample_accession"]]
        denom = sum(float(count) for count in taxon_counts.values())
        denom = denom if denom > 0.0 else 1.0
        for taxon, count in taxon_counts.items():
            if taxon in known_taxa:
                x[row_idx, taxon_to_col[taxon]] = float(count) / denom
    return x


def build_count_matrix(sample_rows, counts_by_biosample, taxa):
    taxon_to_col = {taxon: idx for idx, taxon in enumerate(taxa)}
    x = np.zeros((len(sample_rows), len(taxa)), dtype=np.float64)
    for row_idx, row in enumerate(sample_rows):
        taxon_counts = counts_by_biosample[row["biosample_accession"]]
        for taxon, count in taxon_counts.items():
            col_idx = taxon_to_col.get(taxon)
            if col_idx is not None:
                x[row_idx, col_idx] = float(count)
    return x


def select_train_taxa(train_rows, counts_by_biosample, min_samples):
    prevalence: dict[str, int] = defaultdict(int)
    for row in train_rows:
        for taxon, count in counts_by_biosample[row["biosample_accession"]].items():
            if count > 0:
                prevalence[taxon] += 1
    return sorted([taxon for taxon, n in prevalence.items() if n >= min_samples])


def closure(x_counts: np.ndarray, pseudo_count: float) -> np.ndarray:
    x = x_counts + pseudo_count
    row_sums = x.sum(axis=1, keepdims=True)
    row_sums[row_sums <= 0.0] = 1.0
    return x / row_sums


def clr_transform(x_counts: np.ndarray, pseudo_count: float) -> np.ndarray:
    rel = closure(x_counts, pseudo_count)
    log_rel = np.log(rel)
    return log_rel - log_rel.mean(axis=1, keepdims=True)


def apply_transform(x_counts: np.ndarray, transform: str, pseudo_count: float) -> np.ndarray:
    if transform == "raw":
        return closure(x_counts, pseudo_count)
    if transform == "log1p":
        return np.log1p(closure(x_counts, pseudo_count))
    if transform == "clr":
        return clr_transform(x_counts, pseudo_count)
    raise RuntimeError(f"Unsupported transform: {transform}")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = read_single_row(Path(args.selected_trial))
    counts = load_rank_counts(Path(args.summary_root), args.rank_level)
    core_rows = sorted(
        load_core_rows(Path(args.run_index)),
        key=lambda r: (r["environment"], r["benchmark_project_id"], r["biosample_accession"]),
    )
    label_to_idx = {label: idx for idx, label in enumerate(ENV_ORDER)}
    y = np.array([label_to_idx[row["environment"]] for row in core_rows], dtype=np.int64)

    if args.model_type == "xgboost":
        from xgboost import XGBClassifier

        train_taxa = sorted({taxon for row in core_rows for taxon in counts[row["biosample_accession"]].keys()})
        x = build_relative_abundance_matrix(core_rows, counts, train_taxa)
        model = XGBClassifier(
            objective="multi:softprob",
            num_class=len(ENV_ORDER),
            n_estimators=int(float(selected["n_estimators"])),
            max_depth=int(float(selected["max_depth"])),
            learning_rate=float(selected["learning_rate"]),
            subsample=float(selected["subsample"]),
            colsample_bytree=float(selected["colsample_bytree"]),
            min_child_weight=float(selected["min_child_weight"]),
            reg_lambda=float(selected["reg_lambda"]),
            reg_alpha=float(selected["reg_alpha"]),
            gamma=float(selected["gamma"]),
            eval_metric="mlogloss",
            random_state=args.seed,
            n_jobs=args.xgb_n_jobs,
            tree_method="hist",
        )
        model.fit(x, y)
        payload = {
            "model": model,
            "model_type": args.model_type,
            "rank_level": args.rank_level,
            "train_taxa": train_taxa,
            "label_order": ENV_ORDER,
            "selected_trial": selected,
        }
    else:
        prevalence_min_samples = int(float(selected.get("prevalence_min_samples", args.prevalence_min_samples)))
        pseudo_count = float(selected.get("pseudo_count", args.pseudo_count))
        transform = selected.get("transform", args.transform)
        train_taxa = select_train_taxa(core_rows, counts, prevalence_min_samples)
        x_counts = build_count_matrix(core_rows, counts, train_taxa)
        x = apply_transform(x_counts, transform, pseudo_count)
        mean = x.mean(axis=0, keepdims=True)
        std = x.std(axis=0, keepdims=True)
        std[std < 1e-8] = 1.0
        x = (x - mean) / std
        model = LogisticRegression(
            solver="saga",
            penalty="elasticnet",
            C=float(selected["c_value"]),
            l1_ratio=float(selected["l1_ratio"]),
            max_iter=args.max_iter,
            random_state=args.seed,
        )
        model.fit(x, y)
        payload = {
            "model": model,
            "model_type": args.model_type,
            "rank_level": args.rank_level,
            "train_taxa": train_taxa,
            "label_order": ENV_ORDER,
            "selected_trial": selected,
            "transform": transform,
            "pseudo_count": pseudo_count,
            "prevalence_min_samples": prevalence_min_samples,
            "mean": mean,
            "std": std,
        }
    with (out_dir / "model.pkl").open("wb") as handle:
        pickle.dump(payload, handle)
    receipt_dir = out_dir.parent if out_dir.name == "model" and out_dir.parent.parent.name == "members" else out_dir
    write_json(receipt_dir / "COMPLETE.json", {"model_sha256": sha256_file(out_dir / "model.pkl")})
    summary_row = {
        "model_type": args.model_type,
        "rank_level": args.rank_level,
        "n_core_samples": len(core_rows),
        "n_features": len(train_taxa),
        "selected_trial_id": selected.get("trial_id") or selected.get("selected_trial_id") or selected.get("tag", ""),
    }
    write_tsv(out_dir / "training_summary.tsv", [summary_row], list(summary_row.keys()))


if __name__ == "__main__":
    main()

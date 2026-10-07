#!/usr/bin/env python3
from __future__ import annotations

import argparse
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from method_benchmark_common import load_outer_layout_rows, read_tsv, write_tsv

ENV_ORDER = ["Gut", "Soil", "Marine", "Freshwater", "Wastewater"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--outer-layout", required=True)
    p.add_argument("--outer-summary-root", required=True)
    p.add_argument("--model-path", required=True)
    p.add_argument("--out-dir", required=True)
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


def metric_rows(y_true: np.ndarray, y_pred: np.ndarray):
    acc = float(accuracy_score(y_true, y_pred))
    macro_all5 = float(f1_score(y_true, y_pred, labels=np.arange(len(ENV_ORDER)), average="macro", zero_division=0))
    per_class = []
    for idx, label in enumerate(ENV_ORDER):
        support = int(np.sum(y_true == idx))
        f1 = f1_score(y_true == idx, y_pred == idx, zero_division=0)
        per_class.append({"class_label": label, "f1": f"{f1:.6f}", "support": support})
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(ENV_ORDER)))
    confusion = []
    for i, label in enumerate(ENV_ORDER):
        row = {"true_label": label}
        for j, pred_label in enumerate(ENV_ORDER):
            row[f"pred_{pred_label}"] = int(cm[i, j])
        confusion.append(row)
    return acc, macro_all5, per_class, confusion


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with Path(args.model_path).open("rb") as handle:
        payload = pickle.load(handle)
    rank_level = payload["rank_level"]
    outer_rows = sorted(
        load_outer_layout_rows(Path(args.outer_layout)),
        key=lambda r: (r["environment"], r["benchmark_project_id"], r["biosample_accession"]),
    )
    outer_counts = load_rank_counts(Path(args.outer_summary_root), rank_level)
    label_to_idx = {label: idx for idx, label in enumerate(ENV_ORDER)}
    y_true = np.array([label_to_idx[row["environment"]] for row in outer_rows], dtype=np.int64)
    if payload["model_type"] == "xgboost":
        x = build_relative_abundance_matrix(outer_rows, outer_counts, payload["train_taxa"])
    else:
        x_counts = build_count_matrix(outer_rows, outer_counts, payload["train_taxa"])
        x = apply_transform(x_counts, payload["transform"], float(payload["pseudo_count"]))
        x = (x - payload["mean"]) / payload["std"]
    probs = np.asarray(payload["model"].predict_proba(x), dtype=np.float64)
    probs /= probs.sum(axis=1, keepdims=True)
    pred = np.argmax(probs, axis=1).astype(np.int64)
    acc, macro_all5, per_class, confusion = metric_rows(y_true, pred)
    env_counts = Counter(row["environment"] for row in outer_rows)
    prediction_rows = []
    for i, row in enumerate(outer_rows):
        pr = probs[i]
        top2 = np.argsort(pr)[-2:][::-1]
        prediction_rows.append(
            {
                "biosample_accession": row["biosample_accession"],
                "benchmark_project_id": row["benchmark_project_id"],
                "run_accession": row["run_accession"],
                "true_label": row["environment"],
                "predicted_label": ENV_ORDER[int(pred[i])],
                "correct": str(row["environment"] == ENV_ORDER[int(pred[i])]),
                "top1_label": ENV_ORDER[int(top2[0])],
                "top1_probability": f"{float(pr[int(top2[0])]):.8f}",
                "top2_label": ENV_ORDER[int(top2[1])],
                "top2_probability": f"{float(pr[int(top2[1])]):.8f}",
                **{f"prob_{label}": f"{float(pr[label_to_idx[label]]):.8f}" for label in ENV_ORDER},
            }
        )
    summary_row = {
        "rank_level": rank_level,
        "model": f"kraken2_{rank_level}_{payload['model_type']}_fullcore_final_outer50",
        "selection_protocol": "six_inner_selected_outer_configs_each_refit_on_all_150_core",
        "n_outer_test_samples": len(outer_rows),
        "outer_env_counts": ";".join(f"{env}:{env_counts.get(env, 0)}" for env in ENV_ORDER),
        "accuracy": f"{acc:.6f}",
        "macro_f1_all5": f"{macro_all5:.6f}",
    }
    write_tsv(out_dir / "environment_prediction_summary.tsv", [summary_row], list(summary_row.keys()))
    write_tsv(out_dir / "predictions.tsv", prediction_rows, list(prediction_rows[0].keys()))
    write_tsv(out_dir / "per_class_f1.tsv", per_class, ["class_label", "f1", "support"])
    write_tsv(out_dir / "confusion_matrix.tsv", confusion, ["true_label"] + [f"pred_{label}" for label in ENV_ORDER])


if __name__ == "__main__":
    main()

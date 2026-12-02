#!/usr/bin/env python3
"""Build the 2,000-fragment benchmark table and matched-depth summary from held-out predictions.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "taxonomy"))
from aggregate_xgb64_main import fit_rows as xgb_fold_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kmeans_xgb.kmeans.aggregate_nested_cv import read_oof_predictions as read_kmeans_xgb_oof

ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[3])))
ANALYSES = ROOT / "embedding_results/method_benchmark_data_20260503/analyses"
CLASSES = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")
DEPTHS = (5, 10, 20, 50, 100, 300, 500, 1000, 1500, 2000)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gmm_predictions(analyses: Path) -> list[Path]:
    root = analyses / "ont_gmm_full_depth/results/unsupervised"
    folds = sorted(root.glob("outer_fold_*/outer_predictions.tsv"))
    if folds:
        if len(folds) != 6:
            raise ValueError(f"Incomplete GMM fold predictions: {root}")
        return folds
    return [root / "outer_predictions.tsv"]


def lda_prediction_paths(analyses: Path) -> list[Path]:
    root = analyses / "ont_kmeans_lda/replications"
    expected = {f"codebook_{codebook}_lda_{lda}" for codebook in range(1, 4) for lda in range(1, 4)}
    paths = {p.parent.name: p for p in root.glob("codebook_*_lda_*/outer_predictions.tsv") if p.is_file()}
    if paths.keys() != expected:
        raise ValueError(f"Incorrect K-means + LDA replications in {root}: "
                         f"missing {sorted(expected - paths.keys())}, unexpected {sorted(paths.keys() - expected)}")
    return [paths[name] for name in sorted(expected)]


def family_xgb_paths() -> list[Path]:
    root = ANALYSES / "ont_test_time_depth/xgb"
    paths = [root / f"outer_fold_{fold:02d}/predictions.tsv" for fold in range(1, 7)]
    for path in paths:
        marker = path.parent / "COMPLETE.json"
        done = json.loads(marker.read_text())
        if done["predictions_sha256"] != sha256(path):
            raise ValueError(f"Changed XGBoost predictions: {path}")
        model = path.parent / "fitted_model.joblib"
        if done["fitted_model_sha256"] != sha256(model):
            raise ValueError(f"Changed fitted XGBoost model: {model}")
    return paths


def prediction_record(row, path, sample="sample_id", fold="outer_fold", truth="true_label", prefix="prob_"):
    key = row[sample]
    probabilities = np.array([float(row[f"{prefix}{label}"]) for label in CLASSES])
    if not np.isfinite(probabilities).all() or not np.isclose(probabilities.sum(), 1, atol=1e-5):
        raise ValueError(f"Invalid probabilities: {path}, {key}")
    fold_id = row[fold] if fold in row else path.parent.name.removeprefix("outer_fold_")
    return key, (int(fold_id), row[truth], probabilities)


def kmeans_xgb_predictions(analyses: Path):
    root = analyses / "ont_kmeans_xgb/results"
    rows, paths = read_kmeans_xgb_oof(root)
    return dict(prediction_record(row, root, sample="biosample_accession") for row in rows), paths


def load_predictions(paths: list[Path], *, sample: str = "sample_id",
                     fold: str = "outer_fold", truth: str = "true_label",
                     prefix: str = "prob_", filters: dict[str, str] | None = None) -> dict:
    found = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        for row in read_tsv(path):
            if filters and any(row[key] != value for key, value in filters.items()):
                continue
            key, value = prediction_record(row, path, sample, fold, truth, prefix)
            if key in found:
                raise ValueError(f"Duplicate BioSample {key}: {path}")
            found[key] = value
    return found


def load_ten_seed(paths: list[Path]) -> dict:
    grouped = defaultdict(dict)
    identities = {}
    for path in paths:
        for row in read_tsv(path):
            if (row["depth"], row["replicate"]) != ("2000", "1"):
                continue
            sample = row["sample_id"]
            seed = int(row["seed_index"])
            identity = (int(row["outer_fold"]), row["true_label"])
            if sample in identities and identities[sample] != identity:
                raise ValueError(f"Inconsistent ten-seed identity: {sample}")
            if seed in grouped[sample]:
                raise ValueError(f"Duplicate seed {seed}: {sample}")
            identities[sample] = identity
            grouped[sample][seed] = np.array([float(row[f"prob_{c}"]) for c in CLASSES])
    result = {}
    for sample, by_seed in grouped.items():
        if set(by_seed) != set(range(1, 11)):
            raise ValueError(f"Incomplete ten-seed ensemble: {sample}")
        result[sample] = (*identities[sample], np.mean([by_seed[i] for i in range(1, 11)], axis=0))
    return result


def score(predictions: dict, reference: dict, subset: list[str] | None = None) -> dict:
    if set(predictions) != set(reference):
        raise ValueError(f"OOF sample mismatch: {len(predictions)} vs {len(reference)}")
    samples = sorted(reference) if subset is None else subset
    for sample in samples:
        fold, truth, _ = predictions[sample]
        if (fold, truth) != reference[sample]:
            raise ValueError(f"OOF fold/label mismatch: {sample}")
    y = np.array([CLASSES.index(predictions[s][1]) for s in samples])
    probabilities = np.stack([predictions[s][2] for s in samples])
    guessed = np.argmax(probabilities, axis=1)
    return {
        "macro_f1": f1_score(y, guessed, labels=np.arange(5), average="macro", zero_division=0),
        "macro_precision": precision_score(y, guessed, labels=np.arange(5), average="macro", zero_division=0),
        "accuracy": accuracy_score(y, guessed),
        "macro_auroc": roc_auc_score(y, probabilities, labels=np.arange(5), multi_class="ovr", average="macro"),
    }


def build_table(reference: dict) -> tuple[list[dict], dict[str, dict]]:
    a = ANALYSES
    kmeans, kmeans_sources = kmeans_xgb_predictions(a)
    tax = a / "ont_taxonomy_full_depth/performance"
    xgb = a / "ont_taxonomy_matched_depth"
    provenance = {}
    loaded = {}
    for model in ("XGBoost", "Elastic net", "ABMIL"):
        for rank in ("family", "genus", "species"):
            if model == "XGBoost" and rank == "family":
                paths = family_xgb_paths()
                values = load_predictions(paths, filters={"depth": "2000", "replicate": "1"})
            elif model == "XGBoost":
                saved = xgb / "performance" / f"xgb64_{rank}_oof_predictions.tsv"
                selected, sources = xgb_fold_rows(xgb / "results", rank, saved)
                paths = [Path(source) for source in sources]
                values = dict(prediction_record(row, xgb) for row in selected)
            else:
                stem = "elastic_net" if model == "Elastic net" else "abmil"
                paths = [tax / f"{stem}_{rank}_oof_predictions.tsv"]
                values = load_predictions(paths, sample="biosample_accession", fold="fold")
            label = f"Taxonomy {rank} + {model}"
            loaded[label] = ("Taxonomy", [values])
            provenance[label] = paths
    specs = [
        ("Evo2 ABMIL (3 seeds)", "Evo2", [a / f"ont_evo2_depth/units/depth_2000/outer_fold_{fold:02d}/ensemble_predictions.tsv" for fold in range(1, 7)], {"filters": {"depth": "2000", "replicate": "1"}}),
        ("Evo2 GMM soft assignment", "Evo2", gmm_predictions(a), {}),
    ]
    for label, group, paths, options in specs:
        loaded[label] = (group, [load_predictions(paths, **options)])
        provenance[label] = paths
    provenance["Evo2 K-means + XGBoost"] = kmeans_sources
    loaded["Evo2 K-means + XGBoost"] = ("Evo2", [kmeans])
    ten_paths = sorted((a / "ont_seed_ensemble/saturation_units").glob("outer_fold_*/predictions.tsv"))
    if len(ten_paths) != 6:
        raise ValueError("Expected six ten-seed outer-fold prediction files")
    loaded["Evo2 ABMIL (10 seeds)"] = ("Evo2", [load_ten_seed(ten_paths)])
    provenance["Evo2 ABMIL (10 seeds)"] = ten_paths
    lda_paths = lda_prediction_paths(a)
    loaded["Evo2 K-means + LDA"] = ("Evo2", [load_predictions([p], sample="biosample_accession", truth="environment", prefix="probability_") for p in lda_paths])
    provenance["Evo2 K-means + LDA"] = lda_paths
    rows = []
    for label, (group, realizations) in loaded.items():
        for prediction in realizations:
            if len(prediction) != 150:
                raise ValueError(f"{label}: expected 150 BioSamples, found {len(prediction)}")
            folds = Counter(v[0] for v in prediction.values())
            if folds != {i: 25 for i in range(1, 7)}:
                raise ValueError(f"{label}: incorrect outer-fold sizes: {folds}")
        model_scores = [score(p, reference) for p in realizations]
        metrics = {key: float(np.mean([s[key] for s in model_scores])) for key in model_scores[0]}
        fold_scores = [np.mean([score(p, reference, [s for s in sorted(reference) if reference[s][0] == fold])["macro_f1"] for p in realizations]) for fold in range(1, 7)]
        rows.append({"method": label, "group": group, "depth": 2000, "n_biosamples": 150,
                     "n_outer_folds": 6, "n_protocol_models": len(realizations),
                     **{key: f"{value:.12f}" for key, value in metrics.items()},
                     "fold_mean_macro_f1": f"{np.mean(fold_scores):.12f}",
                     "fold_sd_macro_f1": f"{np.std(fold_scores, ddof=1):.12f}"})
    return rows, {label: {str(p.resolve()): sha256(p) for p in paths} for label, paths in provenance.items()}


def load_depth_series(xgb_endpoint_f1: float) -> tuple[list[dict], dict]:
    a = ANALYSES
    main = a / "ont_matched_depth"
    ablation = a / "ont_evo2_depth/matched_controls/aggregate"
    definitions = [
        ("Taxonomy family XGBoost", main / "taxonomy_xgb", "#B77900", "Main"),
        ("Taxonomy species elastic net", main / "taxonomy_elastic_net", "#C32F27", "Main"),
        ("Taxonomy genus ABMIL", main / "taxonomy_abmil_genus", "#913F65", "Main"),
        ("Taxonomy species ABMIL", main / "taxonomy_abmil", "#B25891", "Rank sensitivity"),
        ("Evo2 ABMIL (3 seeds)", main / "evo2_abmil", "#175AA1", "Main"),
        ("Evo2 ABMIL (10 seeds)", a / "ont_evo2_depth/matched_10seed_aggregate", "#4F86BD", "Seed sensitivity"),
        ("Evo2 GMM soft assignment", main / "gmm_soft_assignment", "#16805C", "Main"),
        ("Evo2 mean pooling", ablation / "mean_pooling", "#2185B5", "Ablation"),
        ("TNF ABMIL", ablation / "tnf_abmil", "#7399C2", "Ablation"),
    ]
    rows = []
    provenance = {}
    for label, directory, color, panel in definitions:
        marker = directory / "COMPLETE.json"
        summary = directory / "summary.tsv"
        scores = directory / "all_scores.tsv"
        done = json.loads(marker.read_text())
        if done["summary_sha256"] != sha256(summary) or done.get("scores_sha256", done.get("all_scores_sha256")) != sha256(scores):
            raise ValueError(f"Matched-depth aggregate hash mismatch: {directory}")
        values = read_tsv(summary)
        if len(values) != 10 or {int(r["depth"]) for r in values} != set(DEPTHS):
            raise ValueError(f"Incomplete matched-depth series: {label}")
        actual_scores = read_tsv(scores)
        if len(actual_scores) != 901:
            raise ValueError(f"Expected 900 low-depth scores plus one 2000 score: {label}")
        for item in values:
            depth = int(item["depth"])
            n_models = int(item["n_train_models"])
            n_tests = int(item["n_test_subsets_per_model"])
            if (n_models, n_tests) != ((1, 1) if depth == 2000 else (10, 10)):
                raise ValueError(f"Wrong depth replication: {label}, {depth}")
            endpoint = (xgb_endpoint_f1 if label == "Taxonomy family XGBoost" and depth == 2000
                        else float(item["mean_macro_f1"]))
            rows.append({"method": label, "panel": panel, "depth": depth,
                         "mean_macro_f1": endpoint,
                         "sd_across_model_means": float(item["model_mean_sd"] or 0),
                         "n_train_models": n_models, "n_test_subsets_per_model": n_tests,
                         "color": color})
        provenance[label] = {"summary": str(summary.resolve()), "summary_sha256": sha256(summary),
                             "all_scores": str(scores.resolve()), "all_scores_sha256": sha256(scores),
                             "complete": str(marker.resolve()), "complete_sha256": sha256(marker)}
        if label == "Taxonomy family XGBoost":
            provenance[label]["full_depth_predictions"] = {
                str(path.resolve()): sha256(path) for path in family_xgb_paths()}
    return rows, provenance


def main() -> None:
    split = Path(__file__).resolve().parents[1] / "metadata/core_project_nested_splits.tsv"
    reference = {}
    for row in read_tsv(split):
        if row["split_role"] == "outer_test":
            sample = row["biosample_accession"]
            if sample in reference:
                raise ValueError(f"Duplicate outer test: {sample}")
            reference[sample] = (int(row["outer_fold"]), row["environment"])
    if len(reference) != 150 or Counter(v[1] for v in reference.values()) != {c: 30 for c in CLASSES}:
        raise ValueError("Expected 150 balanced ONT BioSamples across six outer folds")
    table, prediction_inputs = build_table(reference)
    main_f1 = {row["method"]: float(row["macro_f1"]) for row in table}
    depth, depth_inputs = load_depth_series(main_f1["Taxonomy family + XGBoost"])
    endpoints = {row["method"]: row["mean_macro_f1"] for row in depth if row["depth"] == 2000}
    paired = {"Taxonomy family XGBoost": "Taxonomy family + XGBoost",
              "Taxonomy species elastic net": "Taxonomy species + Elastic net",
              "Taxonomy species ABMIL": "Taxonomy species + ABMIL",
              "Taxonomy genus ABMIL": "Taxonomy genus + ABMIL",
              "Evo2 ABMIL (3 seeds)": "Evo2 ABMIL (3 seeds)",
              "Evo2 ABMIL (10 seeds)": "Evo2 ABMIL (10 seeds)",
              "Evo2 GMM soft assignment": "Evo2 GMM soft assignment"}
    for depth_label, table_label in paired.items():
        if abs(endpoints[depth_label] - main_f1[table_label]) > 1e-10:
            raise ValueError(f"Depth-2000/main-table disagreement: {depth_label}")
    results = Path(__file__).resolve().parents[1] / "results"
    table_path = results / "tables/core_model_scores.tsv"
    depth_prefix = results / "ont_depth/depth_matched"
    write_tsv(table_path, table)
    write_tsv(depth_prefix.with_suffix(".tsv"), [{k: v for k, v in row.items() if k != "color"} for row in depth])
    manifest = {"schema_version": 1, "script": str(Path(__file__).resolve()),
                "script_sha256": sha256(Path(__file__)),
                "split_manifest": str(split.resolve()), "split_manifest_sha256": sha256(split),
                "prediction_inputs": prediction_inputs, "depth_inputs": depth_inputs,
                "table": str(table_path.resolve()), "table_sha256": sha256(table_path),
                "depth_data": str(depth_prefix.with_suffix('.tsv').resolve()),
                "depth_data_sha256": sha256(depth_prefix.with_suffix('.tsv')),
                "n_table_methods": len(table), "n_depth_methods": 9,
                "metric_note": "OOF pooled 150-sample scores. LDA metrics are the mean of nine separately scored models. Depth<2000: ten trained models each on ten test subsets; depth 2000: one accepted model and one test set."
                }
    run_records = ROOT / "evaluation"
    run_records.mkdir(parents=True, exist_ok=True)
    (run_records / "core_model_scores.provenance.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"Wrote the {len(table)}-row ONT model summary and the {len(depth)}-point depth summary")


if __name__ == "__main__":
    main()

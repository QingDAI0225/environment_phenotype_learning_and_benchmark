#!/usr/bin/env python3
"""Fit the selected ONT taxonomy classifiers and predict the PacBio subsets."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import sklearn

ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[5])))
PANEL = ROOT / "pacbio_validation/external_test"
FIXED = PANEL / "test_time_saturation"
OUT = ROOT / "pacbio_validation/external_test/train_depth_matched_saturation"
ANALYSES = ROOT / "embedding_results/method_benchmark_data_20260503/analyses"
SOURCE = ANALYSES / "ont_full_depth/embedding"
CLASSES = ("Freshwater", "Gut", "Marine", "Soil", "Wastewater")
TRAIN_ORDER = ("Gut", "Soil", "Marine", "Freshwater", "Wastewater")
DEPTHS = (5, 10, 20, 50, 100, 300, 500, 1000, 1500, 2000)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def pacbio_counts(method: str, depth: int, samples: list[dict], parse_report) -> dict:
    rank = "F" if method == "xgb_family" else "S"
    counts = {}
    if depth == 2000:
        for row in samples:
            path = PANEL / "taxonomy/reports" / f"{row['biosample_accession']}.report.tsv"
            parsed = parse_report(path)
            if parsed["total_reads"] != 2000:
                raise RuntimeError(f"PacBio Kraken report is not 2,000 reads: {path}")
            counts[(1, row["biosample_accession"])] = parsed[f"{'family' if rank == 'F' else 'species'}_counts"]
    else:
        with gzip.open(FIXED / "taxonomy_counts.jsonl.gz", "rt") as f:
            for line in f:
                row = json.loads(line)
                if row["depth"] == depth:
                    vector = {}
                    for item in row["counts"][rank].values():
                        name = str(item["name"])
                        vector[name] = vector.get(name, 0) + int(item["count"])
                    counts[(int(row["replicate"]), row["biosample_accession"])] = vector
    expected = len(samples) * (1 if depth == 2000 else 10)
    if len(counts) != expected:
        raise RuntimeError(f"Incomplete PacBio counts {depth}: {len(counts)} != {expected}")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("xgb_family", "enet_species"), required=True)
    parser.add_argument("--depth", type=int, choices=DEPTHS, required=True)
    parser.add_argument("--fold", type=int, choices=range(1, 7), required=True)
    parser.add_argument("--train-rep", type=int, choices=range(1,11), required=True)
    parser.add_argument("--run-index", type=Path, help="Index used to train the ONT taxonomy fold")
    args = parser.parse_args()
    root = ANALYSES / "ont_taxonomy_matched_depth"
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "taxonomy/matched_depth_retrain"))
    from classical import fit_predict  # noqa: E402
    from common import kraken_counts, parse_report  # noqa: E402
    from splits import split_sample_ids  # noqa: E402
    method, rank = ("xgb", "family") if args.method == "xgb_family" else ("elastic_net", "species")
    source = root / "results" / method / rank / f"depth_{args.depth:04d}" / f"train_rep_{args.train_rep:02d}" / f"outer_fold_{args.fold:02d}"
    marker = json.loads((source / "COMPLETE.json").read_text())
    if marker["artifacts"]["selected_candidate.json"] != sha(source / "selected_candidate.json") or \
       marker["artifacts"]["outer_predictions.tsv"] != sha(source / "outer_predictions.tsv"):
        raise RuntimeError("ONT depth result changed")
    selected = json.loads((source / "selected_candidate.json").read_text())["config"]
    split_path = next(Path(p) for p in marker["identity"]["inputs"] if p.endswith("core_project_nested_splits.tsv"))
    if marker["identity"]["inputs"][str(split_path)] != sha(split_path):
        raise RuntimeError("ONT split changed")
    splits = read_tsv(split_path)
    core = {row["biosample_accession"]: row for row in splits if int(row["outer_fold"]) == args.fold}
    outer_train = set().union(*(split_sample_ids(splits, args.fold, inner, "inner_train")
                                for inner in range(1, 6)))
    outer_test = split_sample_ids(splits, args.fold, 0, "outer_test")
    if len(core) != 150 or len(outer_train) != 125 or len(outer_test) != 25 or outer_train & outer_test:
        raise RuntimeError("Archived BioProject holdout split changed")
    report_root = root / ("reports_2000" if args.depth==2000 else "reports_low9")
    train_raw, _ = kraken_counts(report_root, args.depth, outer_train, rank, range(args.train_rep, args.train_rep+1))
    test_raw, _ = kraken_counts(report_root, args.depth, outer_test, rank, range(1, 2))
    inputs = marker["identity"]["inputs"]
    if args.run_index is not None:
        index_path = args.run_index
    else:
        candidates = []
        for name in inputs:
            path = Path(name)
            if path.suffix == ".tsv" and path.is_file():
                with path.open() as handle:
                    fields = handle.readline().rstrip().split("\t")
                if {"run_accession", "biosample_accession", "embedding_path_l20_frag4000"} <= set(fields):
                    candidates.append(path)
        if len(candidates) != 1:
            raise ValueError("Pass the ONT training index with --run-index")
        index_path = candidates[0]
    if sha(index_path) not in inputs.values():
        raise ValueError("Run index differs from the ONT training inputs")
    order={r["biosample_accession"]:i for i,r in enumerate(read_tsv(index_path))}
    train_order = sorted(outer_train,key=order.__getitem__)
    test_order = sorted(outer_test,key=order.__getitem__)
    train_counts = {sample: train_raw[(args.train_rep, sample)] for sample in train_order}
    test_counts = {sample: test_raw[(1, sample)] for sample in test_order}
    labels = {sample: TRAIN_ORDER.index(row["environment"]) for sample, row in core.items()}
    seed = (20260601 if method == "xgb" else 1729) + args.fold + (args.train_rep-1)*100000
    original_args = SimpleNamespace(xgb_jobs=4, enet_max_iter=20000)
    parity, n_features, converged, fitted = fit_predict(method, selected, train_order,
        test_order, train_counts, test_counts, labels, seed, original_args)
    archived = {row["sample_id"]: row for row in read_tsv(source / "outer_predictions.tsv")
                if int(row["replicate"]) == 1}
    expected = np.asarray([[float(archived[sample][f"prob_{label}"]) for label in TRAIN_ORDER]
                           for sample in test_order])
    parity_error = float(np.abs(parity - expected).max())
    if parity_error > 1e-5 or not converged:
        raise RuntimeError(f"ONT refit predictions differ: {source}, error={parity_error:g}, converged={converged}")
    samples = read_tsv(PANEL / "packed_panel/samples.tsv")
    if not samples or len({r["biosample_accession"] for r in samples}) != len(samples):
        raise RuntimeError("PacBio sample panel changed")
    counts = pacbio_counts(args.method, args.depth, samples, parse_report)
    sample_order = [row["biosample_accession"] for row in samples]
    result = np.empty((1, 1 if args.depth == 2000 else 10, len(samples), 5), dtype=np.float32)
    for rep in range(result.shape[1]):
        eval_counts = {sample: counts[(rep + 1, sample)] for sample in sample_order}
        probs, _, _, _ = fit_predict(method, selected, train_order, sample_order,
            train_counts, eval_counts, labels, seed, original_args, fitted=fitted)
        result[0, rep] = probs[:, [TRAIN_ORDER.index(label) for label in CLASSES]]
    if not np.isfinite(result).all() or not np.allclose(result.sum(axis=-1), 1, atol=1e-5):
        raise RuntimeError("Invalid PacBio probabilities")
    target = OUT / "ten_train_repeats" / args.method / f"depth_{args.depth:04d}" / f"train_rep_{args.train_rep:02d}" / f"outer_fold_{args.fold:02d}"
    target.mkdir(parents=True, exist_ok=True)
    output = target / "probabilities.npz"
    np.savez_compressed(output, probabilities=result, sample_ids=np.asarray(sample_order))
    with (target / "fitted_model.pkl").open("wb") as f:
        pickle.dump(fitted, f, protocol=pickle.HIGHEST_PROTOCOL)
    (target / "COMPLETE.json").write_text(json.dumps({
        "source": str(source), "training_replicate": args.train_rep, "source_selected_sha256": sha(source / "selected_candidate.json"),
        "source_outer_predictions_sha256": sha(source / "outer_predictions.tsv"),
        "pacbio_subset_sha256": sha(FIXED / "subset_indices.npz"),
        "pacbio_packed_complete_sha256": sha(PANEL / "packed_panel/COMPLETE.json"),
        "script_sha256": sha(Path(__file__)), "parity_max_abs_error": parity_error,
        "python": sys.executable, "numpy": np.__version__, "scikit_learn": sklearn.__version__,
        "n_train_features": n_features, "model_sha256": sha(target / "fitted_model.pkl"),
        "probabilities_sha256": sha(output), "shape": list(result.shape)}, indent=2, sort_keys=True) + "\n")
    print(f"[COMPLETE] {args.method} depth={args.depth} fold={args.fold} ONT parity={parity_error:.3g}", flush=True)


if __name__ == "__main__":
    main()

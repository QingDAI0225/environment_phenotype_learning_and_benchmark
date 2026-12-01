#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from method_benchmark_common import read_tsv, selected_combos, write_tsv


BASE_COMBO_KEYS = {
    ("blocks20_mlp_l3", "frag2000_reads5000"),
    ("blocks20_mlp_l3", "frag4000_reads2000"),
    ("blocks27_mlp_l3", "frag2000_reads5000"),
    ("blocks27_mlp_l3", "frag4000_reads2000"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-cache-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--k", type=int, default=64)
    parser.add_argument("--embedding-mode", choices=["shift0", "shift0_rc"], default="shift0")
    parser.add_argument(
        "--combo",
        action="append",
        default=[],
        help="Optional combo filter in layer_dir:frag_dir format",
    )
    return parser.parse_args()


def normalize_embedding(path: Path) -> np.ndarray:
    arr = np.load(path).astype(np.float32, copy=False).ravel()
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr
    return arr / norm


def assignment_with_distance(rows: list[dict[str, str]], centers: np.ndarray) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for row in rows:
        cluster = int(row["cluster"])
        emb = normalize_embedding(Path(row["embedding_path"]))
        center = centers[cluster]
        dist = float(np.linalg.norm(emb - center))
        out.append({**row, "cluster": cluster, "distance_to_centroid": dist})
    return out


def aggregate_features(
    rows: list[dict[str, object]],
    train_cluster_p95: np.ndarray,
    k: int,
) -> tuple[list[dict[str, object]], np.ndarray]:
    sample_rows: dict[str, dict[str, object]] = {}
    cluster_counts: dict[str, np.ndarray] = {}
    cluster_dists: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))

    for row in rows:
        biosample = str(row["biosample_accession"])
        cluster = int(row["cluster"])
        dist = float(row["distance_to_centroid"])
        if biosample not in sample_rows:
            sample_rows[biosample] = {
                "environment": row["environment"],
                "benchmark_project_id": row["benchmark_project_id"],
                "source_bioproject_accession": row["source_bioproject_accession"],
                "biosample_accession": biosample,
                "run_accession": row["run_accession"],
            }
            cluster_counts[biosample] = np.zeros(k, dtype=np.float64)
        cluster_counts[biosample][cluster] += 1.0
        cluster_dists[biosample][cluster].append(dist)

    ordered = sorted(sample_rows.values(), key=lambda r: (r["environment"], r["benchmark_project_id"], r["biosample_accession"]))
    feature_matrix = np.zeros((len(ordered), k * 4), dtype=np.float64)
    out_rows: list[dict[str, object]] = []

    for i, meta in enumerate(ordered):
        biosample = str(meta["biosample_accession"])
        counts = cluster_counts[biosample]
        total = float(np.sum(counts))
        abundance = counts / total if total > 0.0 else np.zeros(k, dtype=np.float64)
        mean_dist = np.zeros(k, dtype=np.float64)
        sd_dist = np.zeros(k, dtype=np.float64)
        high_frac = np.zeros(k, dtype=np.float64)
        for cluster in range(k):
            vals = cluster_dists[biosample].get(cluster, [])
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            mean_dist[cluster] = float(arr.mean())
            sd_dist[cluster] = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
            high_frac[cluster] = float(np.mean(arr > train_cluster_p95[cluster]))
        features = np.concatenate([abundance, mean_dist, sd_dist, high_frac], dtype=np.float64)
        feature_matrix[i] = features
        row = {
            **meta,
            **{f"abundance_{j}": f"{abundance[j]:.8f}" for j in range(k)},
            **{f"mean_dist_{j}": f"{mean_dist[j]:.8f}" for j in range(k)},
            **{f"sd_dist_{j}": f"{sd_dist[j]:.8f}" for j in range(k)},
            **{f"high_dist_frac_{j}": f"{high_frac[j]:.8f}" for j in range(k)},
        }
        out_rows.append(row)
    return out_rows, feature_matrix


def main() -> None:
    args = parse_args()
    cache_root = Path(args.feature_cache_dir)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    combos = [
        combo for combo in selected_combos(args.combo)
        if (combo[0], combo[1]) in BASE_COMBO_KEYS
    ]
    if not combos:
        raise RuntimeError("No valid centroid-diagnostic combos selected")

    for layer_dir, frag_dir, _, layer_label, fragment_label, _ in combos:
        config_suffix = f"k{args.k}_{args.embedding_mode}_feature_cache"
        cache_dir = cache_root / layer_dir / frag_dir / config_suffix
        if not cache_dir.exists():
            raise RuntimeError(f"Missing cache dir: {cache_dir}")
        out_dir = out_root / layer_dir / frag_dir / f"k{args.k}_{args.embedding_mode}_centroid_features"
        out_dir.mkdir(parents=True, exist_ok=True)

        all_rows: list[dict[str, object]] = []
        manifest = read_tsv(cache_dir / "cache_manifest.tsv")
        if len(manifest) != 1:
            raise RuntimeError(f"Expected one manifest row in {cache_dir}")

        for fold_dir in sorted(cache_dir.glob("fold_*")):
            fold_id = int(fold_dir.name.split("_")[1])
            out_fold_dir = out_dir / f"fold_{fold_id}"
            out_fold_dir.mkdir(parents=True, exist_ok=True)
            centers = np.load(fold_dir / "kmeans_centers.npy").astype(np.float32, copy=False)
            train_assign_rows = assignment_with_distance(read_tsv(fold_dir / "cluster_assignments.tsv"), centers)
            test_assign_rows = [row for row in train_assign_rows if row["split"] == "test"]
            train_assign_rows = [row for row in train_assign_rows if row["split"] == "train"]

            train_cluster_p95 = np.zeros(args.k, dtype=np.float64)
            for cluster in range(args.k):
                vals = [float(row["distance_to_centroid"]) for row in train_assign_rows if int(row["cluster"]) == cluster]
                if vals:
                    train_cluster_p95[cluster] = float(np.quantile(np.asarray(vals, dtype=np.float64), 0.95))

            train_sample_rows, _ = aggregate_features(train_assign_rows, train_cluster_p95, args.k)
            test_sample_rows, _ = aggregate_features(test_assign_rows, train_cluster_p95, args.k)

            fields = [
                "environment",
                "benchmark_project_id",
                "source_bioproject_accession",
                "biosample_accession",
                "run_accession",
            ] + [f"abundance_{j}" for j in range(args.k)] + [f"mean_dist_{j}" for j in range(args.k)] + [f"sd_dist_{j}" for j in range(args.k)] + [f"high_dist_frac_{j}" for j in range(args.k)]
            write_tsv(out_fold_dir / "train_biosample_centroid_features.tsv", train_sample_rows, fields)
            write_tsv(out_fold_dir / "test_biosample_centroid_features.tsv", test_sample_rows, fields)
            write_tsv(out_fold_dir / "train_cluster_p95.tsv", [{"cluster": c, "train_cluster_p95": f"{train_cluster_p95[c]:.8f}"} for c in range(args.k)], ["cluster", "train_cluster_p95"])

            for row in train_sample_rows:
                all_rows.append({"fold": fold_id, "split": "train", **row})
            for row in test_sample_rows:
                all_rows.append({"fold": fold_id, "split": "test", **row})

        fields_all = ["fold", "split", "environment", "benchmark_project_id", "source_bioproject_accession", "biosample_accession", "run_accession"] + [f"abundance_{j}" for j in range(args.k)] + [f"mean_dist_{j}" for j in range(args.k)] + [f"sd_dist_{j}" for j in range(args.k)] + [f"high_dist_frac_{j}" for j in range(args.k)]
        write_tsv(out_dir / "biosample_centroid_features.tsv", all_rows, fields_all)
        write_tsv(
            out_dir / "centroid_feature_manifest.tsv",
            [
                {
                    "layer_dir": layer_dir,
                    "frag_dir": frag_dir,
                    "layer_label": layer_label,
                    "fragment_label": fragment_label,
                    "embedding_mode": args.embedding_mode,
                    "k": args.k,
                    "feature_dim": args.k * 4,
                }
            ],
            ["layer_dir", "frag_dir", "layer_label", "fragment_label", "embedding_mode", "k", "feature_dim"],
        )


if __name__ == "__main__":
    main()

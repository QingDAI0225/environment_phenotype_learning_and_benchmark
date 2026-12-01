#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from method_benchmark_common import (
    abundance_by_biosample,
    chunk_indices_by_biosamples,
    load_core_rows,
    load_matrix_and_metadata,
    make_folds,
    selected_combos,
    write_tsv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-index", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--k", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260505)
    parser.add_argument(
        "--sampling-seed",
        type=int,
        default=None,
        help="Optional fixed chunk-selection seed, independent of K-means initialization.",
    )
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--algorithm", choices=["minibatch", "full"], default="minibatch")
    parser.add_argument("--embedding-mode", choices=["shift0", "shift0_rc", "rc_only"], default="shift0")
    parser.add_argument(
        "--combo",
        action="append",
        default=[],
        help="Optional combo filter in layer_dir:frag_dir format, for example blocks20_mlp_l3:frag2000_reads5000",
    )
    return parser.parse_args()


def write_fold_metadata(path: Path, fold_id: int, heldout: dict[str, str]) -> None:
    rows = [{"fold": fold_id, "environment": env, "heldout_benchmark_project_id": project} for env, project in sorted(heldout.items())]
    write_tsv(path, rows, ["fold", "environment", "heldout_benchmark_project_id"])


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    core_rows = load_core_rows(Path(args.run_index))
    combos = selected_combos(args.combo)

    for layer_dir, frag_dir, path_column, layer_label, fragment_label, reads_per_biosample in combos:
        reads_to_sample = reads_per_biosample if args.embedding_mode in {"shift0", "rc_only"} else reads_per_biosample * 2
        config_suffix = f"k{args.k}_{args.embedding_mode}_feature_cache"
        config_dir = out_root / layer_dir / frag_dir / config_suffix
        config_dir.mkdir(parents=True, exist_ok=True)

        print(f"[INFO] loading embeddings for {layer_label} {fragment_label}")
        sampling_seed = args.seed if args.sampling_seed is None else args.sampling_seed
        matrix, meta_rows, biosample_rows = load_matrix_and_metadata(
            core_rows,
            path_column,
            layer_label,
            reads_to_sample,
            sampling_seed + reads_per_biosample,
            args.embedding_mode,
        )
        print(f"[INFO] cached matrix shape={matrix.shape}")

        folds = make_folds(biosample_rows)
        assignment_rows_all: list[dict[str, object]] = []
        abundance_rows_all: list[dict[str, object]] = []

        for fold in folds:
            fold_id = int(fold["fold"])
            heldout = fold["heldout"]
            fold_dir = config_dir / f"fold_{fold_id}"
            fold_dir.mkdir(parents=True, exist_ok=True)

            train_samples = [row for row in biosample_rows if row["benchmark_project_id"] != heldout[row["environment"]]]
            test_samples = [row for row in biosample_rows if row["benchmark_project_id"] == heldout[row["environment"]]]
            train_biosamples = {row["biosample_accession"] for row in train_samples}
            test_biosamples = {row["biosample_accession"] for row in test_samples}
            train_chunk_idx = chunk_indices_by_biosamples(meta_rows, train_biosamples)
            test_chunk_idx = chunk_indices_by_biosamples(meta_rows, test_biosamples)

            if args.algorithm == "full":
                kmeans = KMeans(
                    n_clusters=args.k,
                    random_state=args.seed + fold_id,
                    n_init=10,
                    max_iter=300,
                    algorithm="lloyd",
                )
            else:
                kmeans = MiniBatchKMeans(
                    n_clusters=args.k,
                    random_state=args.seed + fold_id,
                    batch_size=args.batch_size,
                    n_init=10,
                    max_iter=300,
                    reassignment_ratio=0.01,
                )
            train_chunk_labels = kmeans.fit_predict(matrix[train_chunk_idx])
            test_chunk_labels = kmeans.predict(matrix[test_chunk_idx])
            np.save(fold_dir / "kmeans_centers.npy", kmeans.cluster_centers_)
            write_fold_metadata(fold_dir / "heldout_projects.tsv", fold_id, heldout)

            train_meta_rows = [meta_rows[int(idx)] for idx in train_chunk_idx.tolist()]
            test_meta_rows = [meta_rows[int(idx)] for idx in test_chunk_idx.tolist()]
            fold_assignment_rows = []
            for split, split_meta_rows, split_labels in (
                ("train", train_meta_rows, train_chunk_labels),
                ("test", test_meta_rows, test_chunk_labels),
            ):
                for label, row in zip(split_labels.tolist(), split_meta_rows, strict=True):
                    assignment_row = {
                        "fold": fold_id,
                        "split": split,
                        **row,
                        "cluster": int(label),
                    }
                    fold_assignment_rows.append(assignment_row)
                    assignment_rows_all.append(assignment_row)
            write_tsv(
                fold_dir / "cluster_assignments.tsv",
                fold_assignment_rows,
                [
                    "fold",
                    "split",
                    "environment",
                    "benchmark_project_id",
                    "source_bioproject_accession",
                    "biosample_accession",
                    "run_accession",
                    "read_id",
                    "embedding_path",
                    "cluster",
                ],
            )

            for split, split_meta_rows, split_labels in (
                ("train", train_meta_rows, train_chunk_labels),
                ("test", test_meta_rows, test_chunk_labels),
            ):
                x_split, split_sample_rows = abundance_by_biosample(np.asarray(split_labels, dtype=np.int64), split_meta_rows, args.k)
                split_abundance_rows = []
                for i, row in enumerate(split_sample_rows):
                    abundance_row = {
                        "fold": fold_id,
                        "split": split,
                        **row,
                        **{f"cluster_{j}": f"{x_split[i, j]:.8f}" for j in range(args.k)},
                    }
                    split_abundance_rows.append(abundance_row)
                    abundance_rows_all.append(abundance_row)
                write_tsv(
                    fold_dir / f"{split}_biosample_cluster_abundance.tsv",
                    split_abundance_rows,
                    [
                        "fold",
                        "split",
                        "environment",
                        "benchmark_project_id",
                        "source_bioproject_accession",
                        "biosample_accession",
                        "run_accession",
                    ]
                    + [f"cluster_{j}" for j in range(args.k)],
                )

        write_tsv(
            config_dir / "cluster_assignments.tsv",
            assignment_rows_all,
            [
                "fold",
                "split",
                "environment",
                "benchmark_project_id",
                "source_bioproject_accession",
                "biosample_accession",
                "run_accession",
                "read_id",
                "embedding_path",
                "cluster",
            ],
        )
        write_tsv(
            config_dir / "biosample_cluster_abundance.tsv",
            abundance_rows_all,
            [
                "fold",
                "split",
                "environment",
                "benchmark_project_id",
                "source_bioproject_accession",
                "biosample_accession",
                "run_accession",
            ]
            + [f"cluster_{j}" for j in range(args.k)],
        )
        write_tsv(
            config_dir / "cache_manifest.tsv",
            [
                {
                    "layer_dir": layer_dir,
                    "frag_dir": frag_dir,
                    "layer_label": layer_label,
                    "fragment_label": fragment_label,
                    "embedding_mode": args.embedding_mode,
                    "algorithm": args.algorithm,
                    "k": args.k,
                    "reads_per_biosample": reads_to_sample,
                    "seed": args.seed,
                    "sampling_seed": sampling_seed,
                    "n_biosamples": len(biosample_rows),
                    "n_chunks": matrix.shape[0],
                    "n_dimensions": matrix.shape[1],
                }
            ],
            [
                "layer_dir",
                "frag_dir",
                "layer_label",
                "fragment_label",
                "embedding_mode",
                "algorithm",
                "k",
                "reads_per_biosample",
                "seed",
                "sampling_seed",
                "n_biosamples",
                "n_chunks",
                "n_dimensions",
            ],
        )


if __name__ == "__main__":
    main()

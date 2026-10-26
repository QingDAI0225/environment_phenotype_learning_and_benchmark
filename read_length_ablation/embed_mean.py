#!/usr/bin/env python3
"""Evo2 7B L20 read means, then sample mean; no millions of per-read files."""
from __future__ import annotations

import argparse
import fcntl
import json
import re
import sys
import time

import numpy as np

from common import LAYER, PACKAGE, WORK, core, fasta_path, feature_path, sha

READ = re.compile(r"(?:^|\|)(read\d+)(?:\||$)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample")
    parser.add_argument("--length", type=int, choices=(250, 1000, 2000))
    parser.add_argument("--task-id", type=int, help="1-450: length-major, sorted BioSample order")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--keep-reads", action="store_true",
                        help="Also save a packed read matrix for a possible later ABMIL control")
    args = parser.parse_args()
    if args.task_id is not None:
        if args.sample or args.length or not 1 <= args.task_id <= 450:
            parser.error("--task-id must be 1-450 and used without --sample/--length")
        args.sample = core()[(args.task_id - 1) % 150]["biosample_accession"]
        args.length = (250, 1000, 2000)[(args.task_id - 1) // 150]
    if args.sample is None or args.length is None:
        parser.error("Specify --sample and --length, or --task-id")
    if args.sample not in {r["biosample_accession"] for r in core()}:
        raise RuntimeError(f"Unknown core sample: {args.sample}")
    length = args.length
    # Two partitions may queue the same task. Serialize the check and write so
    # the second task safely reuses the first completed feature.
    lock_path = WORK / "locks" / "evo2" / str(length) / f"{args.sample}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_handle = lock_path.open("w")
    fcntl.flock(lock_handle, fcntl.LOCK_EX)
    batch_size = args.batch_size or {250: 128, 1000: 64, 2000: 32}[length]
    source = fasta_path(args.sample, length)
    source_hash = sha(source)
    dest = feature_path("evo2", length, args.sample)
    marker = dest.with_suffix(".json")
    packed_root = WORK / "packed_evo2" / str(length) / args.sample
    packed_meta = packed_root / "packed_sample_matrix/complete.json"
    if marker.exists():
        done = json.loads(marker.read_text())
        if (done.get("fasta_sha256") == source_hash and dest.is_file()
                and done.get("feature_sha256") == sha(dest)
                and (not args.keep_reads or packed_meta.is_file())):
            print(f"[SKIP] {args.sample} {length}")
            return
        if done.get("fasta_sha256") != source_hash or done.get("feature_sha256") != sha(dest):
            raise RuntimeError(f"Stale Evo2 result: {marker}")
    from Bio import SeqIO
    import torch
    from evo2 import Evo2
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for Evo2 embedding")
    writer = None
    if args.keep_reads:
        sys.path.insert(0, str(PACKAGE / "embedding"))
        from embed_group import PackedSampleMatrixWriter
        writer = PackedSampleMatrixWriter(packed_root, args.sample, LAYER,
                                          torch.cuda.get_device_name(0), 8_000_000 // length)
    model = Evo2("evo2_7b")
    total = np.zeros(4096, dtype=np.float64)
    n = 0
    seen = set()
    batch = []
    t0 = time.monotonic()

    def flush() -> None:
        nonlocal n
        if not batch:
            return
        ids = torch.stack([torch.tensor(model.tokenizer.tokenize(seq), dtype=torch.int)
                           for _, seq in batch]).to("cuda:0")
        with torch.inference_mode():
            _, embeddings = model(ids, return_embeddings=True, layer_names=[LAYER])
            read_means = embeddings[LAYER].mean(dim=1).to(torch.float32).cpu().numpy()
        if read_means.shape != (len(batch), 4096) or not np.isfinite(read_means).all():
            raise RuntimeError("Invalid Evo2 output shape or value")
        norms = np.linalg.norm(read_means, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        total[:] += (read_means / norms).sum(axis=0, dtype=np.float64)
        if writer is not None:
            for (record_id, _), vector in zip(batch, read_means, strict=True):
                writer.add(record_id, vector)
        n += len(batch)
        batch.clear()
        if n % (batch_size * 16) == 0:
            print(f"[PROGRESS] {args.sample} {length} {n}/{8_000_000 // length} "
                  f"elapsed={time.monotonic()-t0:.1f}s", flush=True)
        del ids, embeddings, read_means

    try:
        for record in SeqIO.parse(source, "fasta"):
            if len(record.seq) != length:
                raise RuntimeError(f"Wrong length for {record.id}")
            match = READ.search(record.id)
            if match is None:
                raise RuntimeError(f"Missing parent ID in {record.id}")
            seen.add(match.group(1))
            batch.append((record.id, str(record.seq).upper()))
            if len(batch) == batch_size:
                flush()
        flush()
        if writer is not None:
            writer.finalize()
    except BaseException:
        if writer is not None:
            writer.cleanup()
        raise
    expected = 8_000_000 // length
    if n != expected or len(seen) != 2000:
        raise RuntimeError(f"Expected {expected} fragments from 2000 parents; got {n}/{len(seen)}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".tmp.npy")
    np.save(temp, (total / n).astype(np.float32))
    temp.replace(dest)
    marker.write_text(json.dumps({"sample": args.sample, "length": length, "n_fragments": n,
                                  "n_parent_reads": len(seen), "total_bases": n * length,
                                  "fasta_sha256": source_hash, "feature_sha256": sha(dest),
                                  "model": "evo2_7b", "layer": LAYER,
                                  "pooling": "per-token mean; read L2; sample arithmetic mean",
                                  "batch_size": batch_size, "seconds": time.monotonic() - t0,
                                  "gpu": torch.cuda.get_device_name(0),
                                  "torch": torch.__version__,
                                  "packed_read_matrix": str(packed_meta) if writer is not None else None},
                                 indent=2, sort_keys=True) + "\n")
    print(f"[OK] {args.sample} {length} {n} fragments {time.monotonic()-t0:.1f}s")


if __name__ == "__main__":
    main()

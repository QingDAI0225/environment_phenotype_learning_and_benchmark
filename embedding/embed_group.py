#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import signal
import shutil
import time
import os
from contextlib import ExitStack
from typing import TYPE_CHECKING
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap

if TYPE_CHECKING:
    from Bio import SeqIO as BioSeqIO
    from evo2 import Evo2

torch = None
SeqIO = None

CURRENT_RUN = ""
STATUS_ROOT: Path | None = None


def parse_record_tags(record_id: str) -> dict[str, str]:
    tags: dict[str, str] = {}
    for part in record_id.split("|")[2:]:
        if "=" in part:
            key, value = part.split("=", 1)
            tags[key] = value
    return tags


def safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in name)


def stamp(path: Path, message: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n"
    if message:
        text += message.rstrip() + "\n"
    path.write_text(text)


def on_signal(signum, frame) -> None:  # noqa: ANN001
    name = signal.Signals(signum).name
    if STATUS_ROOT is not None:
        stamp(STATUS_ROOT / "PREEMPTED", f"signal={name} current_run={CURRENT_RUN}")
    raise SystemExit(128 + signum)


def read_runs(path: Path) -> list[str]:
    with path.open(newline="") as handle:
        return [row["run_accession"] for row in csv.DictReader(handle, delimiter="\t")]


def summarize_fasta_records(path: Path) -> tuple[int, dict[int, int]]:
    total = 0
    counts_by_view: dict[int, int] = {}
    for rec in SeqIO.parse(path, "fasta"):
        total += 1
        tags = parse_record_tags(rec.id)
        offset = int(tags.get("offset", "-1"))
        if offset >= 0:
            counts_by_view[offset] = counts_by_view.get(offset, 0) + 1
    return total, counts_by_view


def count_manifest_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open() as handle:
        return sum(1 for line in handle if line.strip())


def fasta_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def packed_view_dir(run_out: Path) -> Path:
    return run_out / "packed_sample_views"


def packed_view_paths(run_out: Path, view_offset: int) -> tuple[Path, Path, Path]:
    root = packed_view_dir(run_out)
    stem = f"view_{view_offset:04d}"
    return root / f"{stem}.npy", root / f"{stem}.rows.jsonl", root / f"{stem}.complete.json"


def packed_view_complete(
    run_out: Path,
    expected_view_counts: dict[int, int],
    layer: str,
) -> bool:
    if not expected_view_counts:
        return True
    for view_offset, expected_rows in expected_view_counts.items():
        matrix_path, rows_path, meta_path = packed_view_paths(run_out, view_offset)
        if not (matrix_path.exists() and rows_path.exists() and meta_path.exists()):
            return False
        payload = json.loads(meta_path.read_text())
        if int(payload.get("view_offset", -1)) != int(view_offset):
            return False
        if int(payload.get("n_rows", -1)) != int(expected_rows):
            return False
        if str(payload.get("layer")) != layer:
            return False
        arr = np.load(matrix_path, mmap_mode="r")
        if arr.ndim != 2 or int(arr.shape[0]) != int(expected_rows):
            return False
        if count_manifest_lines(rows_path) != int(expected_rows):
            return False
    return True


def packed_sample_paths(run_out: Path) -> tuple[Path, Path, Path]:
    root = run_out / "packed_sample_matrix"
    return root / "embeddings.npy", root / "rows.jsonl", root / "complete.json"


def packed_sample_complete(
    run_out: Path,
    expected_rows: int,
    layer: str,
) -> bool:
    matrix_path, rows_path, meta_path = packed_sample_paths(run_out)
    if not (matrix_path.exists() and rows_path.exists() and meta_path.exists()):
        return False
    payload = json.loads(meta_path.read_text())
    if int(payload.get("n_rows", -1)) != int(expected_rows):
        return False
    if str(payload.get("layer")) != layer:
        return False
    arr = np.load(matrix_path, mmap_mode="r")
    if arr.ndim != 2 or int(arr.shape[0]) != int(expected_rows):
        return False
    if count_manifest_lines(rows_path) != int(expected_rows):
        return False
    return True


def run_output_state(
    run_out: Path,
    expected_records: int,
    *,
    expected_view_counts: dict[int, int] | None = None,
    require_packed: bool = False,
    require_packed_sample_matrix: bool = False,
    layer: str | None = None,
) -> dict[str, object]:
    npy_count = sum(1 for _ in run_out.glob("*.npy")) if run_out.exists() else 0
    manifest_path = run_out / "embedding_manifest.jsonl"
    manifest_count = count_manifest_lines(manifest_path)
    completed_stamp = run_out / "RUN_COMPLETED.json"
    packed_complete = True
    if require_packed:
        if layer is None:
            raise RuntimeError("layer is required when require_packed=True")
        packed_complete = packed_view_complete(run_out, expected_view_counts or {}, layer)
    packed_sample_complete_flag = True
    if require_packed_sample_matrix:
        if layer is None:
            raise RuntimeError("layer is required when require_packed_sample_matrix=True")
        packed_sample_complete_flag = packed_sample_complete(run_out, expected_records, layer)
    complete = (
        npy_count == expected_records
        and manifest_count == expected_records
        and packed_complete
        and packed_sample_complete_flag
    )
    return {
        "expected_records": expected_records,
        "npy_count": npy_count,
        "manifest_count": manifest_count,
        "complete": complete,
        "completed_stamp_exists": completed_stamp.exists(),
        "packed_complete": packed_complete,
        "packed_sample_complete": packed_sample_complete_flag,
    }


def write_run_stamp(run_out: Path, name: str, payload: dict[str, object]) -> None:
    payload = dict(payload)
    payload["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (run_out / name).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


class PackedSampleViewWriter:
    def __init__(self, run_out: Path, run_accession: str, layer: str, gpu_label: str, expected_view_counts: dict[int, int]) -> None:
        self.run_out = run_out
        self.run_accession = run_accession
        self.layer = layer
        self.gpu_label = gpu_label
        self.expected_view_counts = {int(k): int(v) for k, v in expected_view_counts.items()}
        self.root = packed_view_dir(run_out)
        self.root.mkdir(parents=True, exist_ok=True)
        self.pid = os.getpid()
        self.emb_dim: int | None = None
        self.cursors = {view: 0 for view in self.expected_view_counts}
        self.memmaps: dict[int, np.memmap] = {}
        self.tmp_matrix_paths: dict[int, Path] = {}
        self.tmp_rows_paths: dict[int, Path] = {}
        self.rows_handles: dict[int, object] = {}

    def _ensure_view(self, view_offset: int, emb_dim: int) -> None:
        if view_offset not in self.expected_view_counts:
            raise RuntimeError(f"Unexpected packed view offset {view_offset} for run {self.run_accession}")
        if self.emb_dim is None:
            self.emb_dim = emb_dim
        elif self.emb_dim != emb_dim:
            raise RuntimeError(
                f"Embedding dim mismatch for packed output in {self.run_accession}: "
                f"expected {self.emb_dim}, saw {emb_dim}"
            )
        if view_offset in self.memmaps:
            return
        matrix_path, rows_path, _ = packed_view_paths(self.run_out, view_offset)
        tmp_matrix = matrix_path.with_suffix(f".{self.pid}.tmp.npy")
        tmp_rows = rows_path.with_suffix(f".{self.pid}.tmp.jsonl")
        self.tmp_matrix_paths[view_offset] = tmp_matrix
        self.tmp_rows_paths[view_offset] = tmp_rows
        self.memmaps[view_offset] = open_memmap(
            tmp_matrix,
            mode="w+",
            dtype=np.float32,
            shape=(self.expected_view_counts[view_offset], emb_dim),
        )
        self.rows_handles[view_offset] = tmp_rows.open("w")

    def add(self, record_id: str, embedding: np.ndarray) -> None:
        tags = parse_record_tags(record_id)
        if "offset" not in tags:
            raise RuntimeError(f"Packed sample/view output requires record_id with offset=... tag: {record_id}")
        view_offset = int(tags["offset"])
        emb = np.asarray(embedding, dtype=np.float32).ravel()
        self._ensure_view(view_offset, int(emb.shape[0]))
        row_idx = self.cursors[view_offset]
        if row_idx >= self.expected_view_counts[view_offset]:
            raise RuntimeError(
                f"Packed sample/view row overflow for run {self.run_accession} view {view_offset}: "
                f"row_idx={row_idx} expected={self.expected_view_counts[view_offset]}"
            )
        self.memmaps[view_offset][row_idx] = emb
        handle = self.rows_handles[view_offset]
        handle.write(json.dumps({"row_idx": row_idx, "record_id": record_id}, sort_keys=True) + "\n")
        self.cursors[view_offset] = row_idx + 1

    def finalize(self) -> None:
        for view_offset, expected_rows in self.expected_view_counts.items():
            seen_rows = self.cursors.get(view_offset, 0)
            if seen_rows != expected_rows:
                raise RuntimeError(
                    f"Packed sample/view incomplete for run {self.run_accession} view {view_offset}: "
                    f"seen={seen_rows} expected={expected_rows}"
                )
            matrix_path, rows_path, meta_path = packed_view_paths(self.run_out, view_offset)
            if view_offset not in self.memmaps:
                raise RuntimeError(f"Packed sample/view writer never initialized for run {self.run_accession} view {view_offset}")
            self.memmaps[view_offset].flush()
            del self.memmaps[view_offset]
            self.rows_handles[view_offset].close()
            os.replace(self.tmp_matrix_paths[view_offset], matrix_path)
            os.replace(self.tmp_rows_paths[view_offset], rows_path)
            payload = {
                "run_accession": self.run_accession,
                "view_offset": view_offset,
                "n_rows": expected_rows,
                "embedding_dim": self.emb_dim,
                "layer": self.layer,
                "gpu_label": self.gpu_label,
                "matrix_path": str(matrix_path),
                "rows_path": str(rows_path),
            }
            meta_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def cleanup(self) -> None:
        for memmap in self.memmaps.values():
            try:
                memmap.flush()
            except Exception:
                pass
        self.memmaps.clear()
        for handle in self.rows_handles.values():
            try:
                handle.close()
            except Exception:
                pass
        self.rows_handles.clear()
        for path in list(self.tmp_matrix_paths.values()) + list(self.tmp_rows_paths.values()):
            try:
                path.unlink()
            except FileNotFoundError:
                pass


class PackedSampleMatrixWriter:
    def __init__(self, run_out: Path, run_accession: str, layer: str, gpu_label: str, expected_rows: int) -> None:
        self.run_out = run_out
        self.run_accession = run_accession
        self.layer = layer
        self.gpu_label = gpu_label
        self.expected_rows = int(expected_rows)
        self.root = run_out / "packed_sample_matrix"
        self.root.mkdir(parents=True, exist_ok=True)
        self.pid = os.getpid()
        self.cursor = 0
        self.emb_dim: int | None = None
        self.memmap: np.memmap | None = None
        self.tmp_matrix_path: Path | None = None
        self.tmp_rows_path: Path | None = None
        self.rows_handle = None

    def _ensure(self, emb_dim: int) -> None:
        if self.emb_dim is None:
            self.emb_dim = emb_dim
        elif self.emb_dim != emb_dim:
            raise RuntimeError(
                f"Embedding dim mismatch for packed sample output in {self.run_accession}: "
                f"expected {self.emb_dim}, saw {emb_dim}"
            )
        if self.memmap is not None:
            return
        matrix_path, rows_path, _ = packed_sample_paths(self.run_out)
        self.tmp_matrix_path = matrix_path.with_suffix(f".{self.pid}.tmp.npy")
        self.tmp_rows_path = rows_path.with_suffix(f".{self.pid}.tmp.jsonl")
        self.memmap = open_memmap(
            self.tmp_matrix_path,
            mode="w+",
            dtype=np.float32,
            shape=(self.expected_rows, emb_dim),
        )
        self.rows_handle = self.tmp_rows_path.open("w")

    def add(self, record_id: str, embedding: np.ndarray) -> None:
        emb = np.asarray(embedding, dtype=np.float32).ravel()
        self._ensure(int(emb.shape[0]))
        if self.memmap is None or self.rows_handle is None:
            raise RuntimeError("packed sample matrix writer was not initialized")
        row_idx = self.cursor
        if row_idx >= self.expected_rows:
            raise RuntimeError(
                f"Packed sample row overflow for {self.run_accession}: "
                f"row_idx={row_idx} expected={self.expected_rows}"
            )
        self.memmap[row_idx] = emb
        self.rows_handle.write(json.dumps({"row_idx": row_idx, "record_id": record_id}, sort_keys=True) + "\n")
        self.cursor += 1

    def finalize(self) -> None:
        if self.cursor != self.expected_rows:
            raise RuntimeError(
                f"Packed sample matrix incomplete for {self.run_accession}: "
                f"seen={self.cursor} expected={self.expected_rows}"
            )
        if self.memmap is None or self.rows_handle is None or self.tmp_matrix_path is None or self.tmp_rows_path is None:
            raise RuntimeError(f"Packed sample matrix writer never initialized for {self.run_accession}")
        matrix_path, rows_path, meta_path = packed_sample_paths(self.run_out)
        self.memmap.flush()
        del self.memmap
        self.memmap = None
        self.rows_handle.close()
        self.rows_handle = None
        os.replace(self.tmp_matrix_path, matrix_path)
        os.replace(self.tmp_rows_path, rows_path)
        payload = {
            "run_accession": self.run_accession,
            "n_rows": self.expected_rows,
            "embedding_dim": self.emb_dim,
            "layer": self.layer,
            "gpu_label": self.gpu_label,
            "matrix_path": str(matrix_path),
            "rows_path": str(rows_path),
        }
        meta_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def cleanup(self) -> None:
        if self.memmap is not None:
            try:
                self.memmap.flush()
            except Exception:
                pass
            self.memmap = None
        if self.rows_handle is not None:
            try:
                self.rows_handle.close()
            except Exception:
                pass
            self.rows_handle = None
        for path in (self.tmp_matrix_path, self.tmp_rows_path):
            if path is None:
                continue
            try:
                path.unlink()
            except FileNotFoundError:
                pass


def flush_batch(
    model: Evo2,
    records: list[tuple[int, str, str]],
    layer: str,
    outdir: Path,
    manifest,
    gpu_label: str,
    run_accession: str,
    packed_writer: PackedSampleViewWriter | None,
    packed_sample_writer: PackedSampleMatrixWriter | None,
) -> float:  # noqa: ANN001
    if not records:
        return 0.0
    lengths = {len(seq) for _, _, seq in records}
    if len(lengths) != 1:
        raise ValueError(f"All records in a batch must have same length, got {sorted(lengths)}")
    t0 = time.perf_counter()
    input_ids = torch.stack([torch.tensor(model.tokenizer.tokenize(seq), dtype=torch.int) for _, _, seq in records], dim=0).to("cuda:0")
    with torch.inference_mode():
        _, embeddings = model(input_ids, return_embeddings=True, layer_names=[layer])
        emb_batch = embeddings[layer].mean(dim=1).to(torch.float32).detach().cpu().numpy()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    for (idx, rec_id, seq), emb in zip(records, emb_batch, strict=True):
        out = outdir / f"{idx:06d}_{safe_name(rec_id)}_{safe_name(layer)}.npy"
        np.save(out, emb.ravel())
        if packed_writer is not None:
            packed_writer.add(rec_id, emb)
        if packed_sample_writer is not None:
            packed_sample_writer.add(rec_id, emb)
        item = {
            "index": idx,
            "record_id": rec_id,
            "length": len(seq),
            "embedding": str(out),
            "shape": list(emb.ravel().shape),
            "run_accession": run_accession,
            "gpu_label": gpu_label,
        }
        manifest.write(json.dumps(item, sort_keys=True) + "\n")
    del embeddings, emb_batch, input_ids
    return elapsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selected-runs", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--status-root", required=True)
    parser.add_argument("--model", default="evo2_7b")
    parser.add_argument("--layer", default="blocks.27.mlp.l3")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gpu-label", required=True)
    parser.add_argument(
        "--resume-mode",
        choices=["skip-complete", "rerun-all"],
        default="skip-complete",
        help="skip-complete leaves complete run directories untouched; rerun-all recomputes every run.",
    )
    parser.add_argument(
        "--incomplete-action",
        choices=["delete", "error"],
        default="delete",
        help="delete removes incomplete run output directories before recomputing; error stops instead.",
    )
    parser.add_argument(
        "--write-packed-sample-views",
        action="store_true",
        help="Also write packed per-run per-view matrices plus row manifests under packed_sample_views/.",
    )
    parser.add_argument(
        "--write-packed-sample-matrix",
        action="store_true",
        help="Also write one packed per-run matrix plus row manifest under packed_sample_matrix/.",
    )
    args = parser.parse_args()
    runs = read_runs(Path(args.selected_runs))
    lock_dir = Path(args.out_root) / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for run in sorted(set(runs)):
            lock = locks.enter_context((lock_dir / f"{run}.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX)
        embed_runs(args, runs)


def embed_runs(args, runs: list[str]) -> None:
    global CURRENT_RUN, STATUS_ROOT, SeqIO
    from Bio import SeqIO as BioSeqIO

    SeqIO = BioSeqIO

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    selected = Path(args.selected_runs)
    input_dir = Path(args.input_dir)
    out_root = Path(args.out_root)
    STATUS_ROOT = Path(args.status_root)
    out_root.mkdir(parents=True, exist_ok=True)
    STATUS_ROOT.mkdir(parents=True, exist_ok=True)
    stamp(STATUS_ROOT / "STARTED", f"selected={selected} batch_size={args.batch_size}")
    stamp(STATUS_ROOT / "RUNNING")

    run_plan = []
    skipped_summaries = []
    for run in runs:
        fasta = input_dir / f"{run}.fragments.fasta"
        if not fasta.exists():
            raise FileNotFoundError(fasta)
        expected_records, expected_view_counts = summarize_fasta_records(fasta)
        if expected_records <= 0:
            raise RuntimeError(f"No FASTA records found for {run}: {fasta}")
        run_out = out_root / run
        input_identity = {"fasta_sha256": fasta_sha256(fasta), "model": args.model, "layer": args.layer}
        state = run_output_state(
            run_out,
            expected_records,
            expected_view_counts=expected_view_counts,
            require_packed=bool(args.write_packed_sample_views),
            require_packed_sample_matrix=bool(args.write_packed_sample_matrix),
            layer=args.layer,
        )
        if args.resume_mode == "skip-complete" and (state["complete"] or state["completed_stamp_exists"]):
            receipt = run_out / "RUN_COMPLETED.json"
            try:
                recorded = json.loads(receipt.read_text())
            except (FileNotFoundError, ValueError):
                recorded = None
            if not isinstance(recorded, dict) or recorded.get("input") != input_identity:
                raise RuntimeError(f"{run}: cannot match existing embeddings to this FASTA, model and layer. "
                                   "Use a new output root or explicitly request --resume-mode rerun-all.")
        if args.resume_mode == "skip-complete" and state["complete"]:
            print(f"[SKIP] {run} complete expected={expected_records} npy={state['npy_count']} manifest={state['manifest_count']}")
            skipped_summaries.append(
                {
                    "run_accession": run,
                    "records_written": 0,
                    "expected_records": expected_records,
                    "forward_seconds": 0.0,
                    "status": "skipped_complete",
                    "existing_npy": state["npy_count"],
                    "existing_manifest_lines": state["manifest_count"],
                }
            )
            continue
        if run_out.exists() and any(run_out.iterdir()) and args.incomplete_action == "error":
            raise RuntimeError(f"Incomplete or forced-rerun output exists for {run}: {state}")
        run_plan.append((run, fasta, expected_records, expected_view_counts, input_identity))

    if not run_plan:
        summary = {
            "model": args.model,
            "layer": args.layer,
            "batch_size": args.batch_size,
            "gpu_label": args.gpu_label,
            "model_load_seconds": 0.0,
            "records_written": 0,
            "forward_seconds": 0.0,
            "seconds_per_record": 0,
            "peak_allocated_gb": 0,
            "peak_reserved_gb": 0,
            "runs": skipped_summaries,
            "resume_mode": args.resume_mode,
            "incomplete_action": args.incomplete_action,
            "write_packed_sample_matrix": bool(args.write_packed_sample_matrix),
        }
        (out_root / "batch_group_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        stamp(STATUS_ROOT / "COMPLETED", "all requested runs were already complete")
        (STATUS_ROOT / "RUNNING").unlink(missing_ok=True)
        print(json.dumps(summary, sort_keys=True))
        return

    global torch
    import torch as torch_module
    from evo2 import Evo2

    torch = torch_module
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    print(f"[INFO] torch={torch.__version__}")
    print(f"[INFO] gpu={torch.cuda.get_device_name(0)}")
    print(f"[INFO] batch_size={args.batch_size}")
    print(f"[INFO] resume_mode={args.resume_mode} incomplete_action={args.incomplete_action}")
    torch.cuda.reset_peak_memory_stats()
    t_load = time.perf_counter()
    model = Evo2(args.model)
    torch.cuda.synchronize()
    model_load_seconds = time.perf_counter() - t_load
    print(f"[INFO] model_load_seconds={model_load_seconds:.3f}")

    total_records = 0
    total_forward = 0.0
    run_summaries = list(skipped_summaries)
    for run, fasta, expected_records, expected_view_counts, input_identity in run_plan:
        CURRENT_RUN = run
        run_out = out_root / run
        if run_out.exists() and args.incomplete_action == "delete":
            shutil.rmtree(run_out)
        run_out.mkdir(parents=True, exist_ok=True)
        manifest_path = run_out / "embedding_manifest.jsonl"
        manifest_tmp = run_out / "embedding_manifest.jsonl.tmp"
        packed_writer = (
            PackedSampleViewWriter(run_out, run, args.layer, args.gpu_label, expected_view_counts)
            if args.write_packed_sample_views
            else None
        )
        packed_sample_writer = (
            PackedSampleMatrixWriter(run_out, run, args.layer, args.gpu_label, expected_records)
            if args.write_packed_sample_matrix
            else None
        )
        write_run_stamp(
            run_out,
            "RUN_STARTED.json",
            {
                "run_accession": run,
                "expected_records": expected_records,
                "layer": args.layer,
                "batch_size": args.batch_size,
                "gpu_label": args.gpu_label,
                "write_packed_sample_views": bool(args.write_packed_sample_views),
                "write_packed_sample_matrix": bool(args.write_packed_sample_matrix),
            },
        )
        written = 0
        run_forward = 0.0
        batch: list[tuple[int, str, str]] = []
        try:
            with manifest_tmp.open("w") as manifest:
                for idx, rec in enumerate(SeqIO.parse(fasta, "fasta"), start=1):
                    batch.append((idx, rec.id, str(rec.seq).upper()))
                    if len(batch) >= args.batch_size:
                        run_forward += flush_batch(
                            model,
                            batch,
                            args.layer,
                            run_out,
                            manifest,
                            args.gpu_label,
                            run,
                            packed_writer,
                            packed_sample_writer,
                        )
                        written += len(batch)
                        if written % 400 == 0:
                            print(f"[PROGRESS] {run} records_written={written}/{expected_records}")
                        batch = []
                if batch:
                    run_forward += flush_batch(
                        model,
                        batch,
                        args.layer,
                        run_out,
                        manifest,
                        args.gpu_label,
                        run,
                        packed_writer,
                        packed_sample_writer,
                    )
                    written += len(batch)
            if written != expected_records:
                raise RuntimeError(f"{run} wrote {written} records, expected {expected_records}")
            if fasta_sha256(fasta) != input_identity["fasta_sha256"]:
                raise RuntimeError(f"{run}: FASTA changed during embedding")
            if packed_writer is not None:
                packed_writer.finalize()
            if packed_sample_writer is not None:
                packed_sample_writer.finalize()
            manifest_tmp.replace(manifest_path)
            final_state = run_output_state(
                run_out,
                expected_records,
                expected_view_counts=expected_view_counts,
                require_packed=bool(args.write_packed_sample_views),
                require_packed_sample_matrix=bool(args.write_packed_sample_matrix),
                layer=args.layer,
            )
            if not final_state["complete"]:
                raise RuntimeError(f"{run} final output is incomplete after write: {final_state}")
        except BaseException as exc:
            if packed_writer is not None:
                packed_writer.cleanup()
            if packed_sample_writer is not None:
                packed_sample_writer.cleanup()
            write_run_stamp(
                run_out,
                "RUN_FAILED.json",
                {
                    "run_accession": run,
                    "expected_records": expected_records,
                    "records_written": written,
                    "error": repr(exc),
                },
            )
            raise
        write_run_stamp(
            run_out,
            "RUN_COMPLETED.json",
            {
                "input": input_identity,
                "run_accession": run,
                "expected_records": expected_records,
                "records_written": written,
                "forward_seconds": run_forward,
                "write_packed_sample_views": bool(args.write_packed_sample_views),
                "write_packed_sample_matrix": bool(args.write_packed_sample_matrix),
            },
        )
        total_records += written
        total_forward += run_forward
        run_summaries.append(
            {
                "run_accession": run,
                "records_written": written,
                "expected_records": expected_records,
                "forward_seconds": run_forward,
                "status": "completed",
            }
        )
        print(f"[OK] {run} records_written={written} forward_seconds={run_forward:.3f}")

    peak_alloc = torch.cuda.max_memory_allocated() / 1024**3
    peak_reserved = torch.cuda.max_memory_reserved() / 1024**3
    summary = {
        "model": args.model,
        "layer": args.layer,
        "batch_size": args.batch_size,
        "gpu_label": args.gpu_label,
        "model_load_seconds": model_load_seconds,
        "records_written": total_records,
        "forward_seconds": total_forward,
        "seconds_per_record": total_forward / total_records if total_records else 0,
        "peak_allocated_gb": peak_alloc,
        "peak_reserved_gb": peak_reserved,
        "runs": run_summaries,
        "resume_mode": args.resume_mode,
        "incomplete_action": args.incomplete_action,
        "write_packed_sample_views": bool(args.write_packed_sample_views),
        "write_packed_sample_matrix": bool(args.write_packed_sample_matrix),
    }
    (out_root / "batch_group_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    stamp(STATUS_ROOT / "COMPLETED", f"records_written={total_records}")
    (STATUS_ROOT / "RUNNING").unlink(missing_ok=True)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()

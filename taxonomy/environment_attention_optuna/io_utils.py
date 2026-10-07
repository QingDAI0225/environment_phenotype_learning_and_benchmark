from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_seed(*parts: object) -> int:
    data = "\0".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:4], "big") & 0x7FFFFFFF


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv_immutable(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write empty TSV: {path}")
    fields = list(rows[0])
    if any(list(row) != fields for row in rows):
        raise RuntimeError(f"Inconsistent TSV fields: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    if path.exists():
        if path.read_bytes() != temporary.read_bytes():
            temporary.unlink()
            raise RuntimeError(f"Immutable TSV mismatch: {path}")
        temporary.unlink()
        return
    os.replace(temporary, path)


def write_json_immutable(path: Path, payload: object) -> None:
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != encoded:
            raise RuntimeError(f"Immutable JSON mismatch: {path}")
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(encoded)
    os.replace(temporary, path)


def file_identities(paths: Iterable[Path]) -> dict[str, dict[str, object]]:
    return {
        path.name: {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "size": path.stat().st_size,
        }
        for path in paths
    }


def verify_identity(identity: dict[str, object], label: str) -> Path:
    path = Path(str(identity["path"]))
    if not path.is_file():
        raise RuntimeError(f"Missing {label}: {path}")
    observed = sha256_file(path)
    if observed != identity["sha256"]:
        raise RuntimeError(
            f"{label} SHA256 mismatch: expected={identity['sha256']} observed={observed}"
        )
    return path

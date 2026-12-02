"""Publish a set of output files with its completion record last."""
import fcntl
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def stage_report(directory: Path, marker: str, optional_files=()):
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temp:
        stage = Path(temp)
        yield stage
        receipt = stage / marker
        if not receipt.is_file():
            raise RuntimeError(f"Missing report file: {marker}")
        directory_fd = os.open(directory, os.O_RDONLY)
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX)
            (directory / marker).unlink(missing_ok=True)
            for name in optional_files:
                if not (stage / name).is_file():
                    (directory / name).unlink(missing_ok=True)
            for path in stage.iterdir():
                if path != receipt:
                    path.replace(directory / path.name)
            receipt.replace(directory / marker)
        finally:
            os.close(directory_fd)

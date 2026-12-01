"""Resolve the destination for generated paper figures."""

import os
from pathlib import Path


def figure_directory():
    default = Path(__file__).resolve().parents[2] / "paper_figures"
    directory = Path(os.environ.get("FIGURE_OUTPUT_DIR", default)).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    return directory

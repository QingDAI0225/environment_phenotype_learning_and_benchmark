#!/usr/bin/env python3
"""Dispatch retained benchmark/report entrypoints; no fitting or scoring implementation."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("analysis", choices=("core", "ont-test-time", "pacbio", "depth-figures", "read-length-figure", "within-taxon", "verify"))
a, rest = p.parse_known_args()
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
if "BENCHMARK_WORKSPACE" in env: env.setdefault("PROJECT_ROOT", env["BENCHMARK_WORKSPACE"])
def run(relative, *args):
    subprocess.run([sys.executable, str(ROOT / relative), *args], cwd=ROOT, env=env, check=True)
if a.analysis == "core":
    if rest: p.error("core takes no extra arguments")
    run("manuscript_evaluation/build_manuscript_results.py")
    run("manuscript_evaluation/summarize_core_oof_confusion.py")
    run("manuscript_evaluation/export_overleaf_core_table.py")
elif a.analysis == "ont-test-time": run("manuscript_evaluation/test_time_saturation/aggregate.py", *rest)
elif a.analysis == "pacbio": run("pacbio_validation/scripts/external_benchmark/run.py", *rest)
elif a.analysis == "depth-figures":
    if rest: p.error("depth-figures takes no extra arguments")
    run("manuscript_evaluation/plot_depth_figures.py")
elif a.analysis == "read-length-figure":
    if rest: p.error("read-length-figure takes no extra arguments")
    env["READ_LENGTH_WORK"] = str(ROOT / "read_length_ablation/results")
    run("read_length_ablation/plot_main_figure.py")
elif a.analysis == "within-taxon":
    if rest: p.error("within-taxon takes no extra arguments")
    run("within_taxon/report.py", "--plot-only")
    run("within_taxon/publication.py")
else: run("tools/verify_release.py", *rest)

#!/usr/bin/env python3
"""Run the ONT and PacBio benchmark analyses."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("analysis", choices=("core", "gmm-pack", "gmm", "ont-test-time", "ont-subsets", "pacbio-panel", "pacbio-inputs", "pacbio-kraken", "pacbio", "figures", "depth-figures", "read-length-figure", "within-taxon", "verify"))
a, rest = p.parse_known_args()
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
if "BENCHMARK_WORKSPACE" in env: env.setdefault("PROJECT_ROOT", env["BENCHMARK_WORKSPACE"])
def run(relative, *args):
    subprocess.run([sys.executable, str(ROOT / relative), *args], cwd=ROOT, env=env, check=True)
if a.analysis == "core":
    if rest: p.error("core takes no extra arguments")
    run("evaluation/build_manuscript_results.py")
    run("evaluation/summarize_core_oof_confusion.py")
    run("evaluation/export_overleaf_core_table.py")
elif a.analysis == "gmm-pack": run("gmm_anchor/anchor_allocation/prepare_packed_embeddings.py", *rest)
elif a.analysis == "gmm": run("gmm_anchor/gmm_anchor_reproduction/run_matched.py", *rest)
elif a.analysis == "ont-test-time": run("evaluation/test_time_saturation/aggregate.py", *rest)
elif a.analysis == "ont-subsets": run("shared/prepare_ont_subsets.py", *rest)
elif a.analysis == "pacbio-kraken": run("pacbio_validation/external_test/classify_fragments.py", *rest)
elif a.analysis == "pacbio-panel": run("pacbio_validation/external_test/build_evaluation_groups.py", *rest)
elif a.analysis == "pacbio-inputs": run("pacbio_validation/external_test/prepare_panel.py", *rest)
elif a.analysis == "pacbio": run("pacbio_validation/scripts/external_benchmark/run.py", *rest)
elif a.analysis == "figures":
    figure_parser = argparse.ArgumentParser(prog="reproduce.py figures")
    figure_parser.add_argument("--output-dir", type=Path, default=ROOT.parent / "paper_figures")
    env["FIGURE_OUTPUT_DIR"] = str(figure_parser.parse_args(rest).output_dir.expanduser().resolve())
    for script in ("plot_depth_figures.py", "plot_within_taxon.py", "plot_read_length.py"):
        run(f"figures/{script}")
elif a.analysis == "depth-figures":
    if rest: p.error("depth-figures takes no extra arguments")
    run("figures/plot_depth_figures.py")
elif a.analysis == "read-length-figure":
    if rest: p.error("read-length-figure takes no extra arguments")
    env["READ_LENGTH_WORK"] = str(ROOT / "read_length_ablation/results")
    run("figures/plot_read_length.py")
elif a.analysis == "within-taxon":
    if rest: p.error("within-taxon takes no extra arguments")
    run("figures/plot_within_taxon.py")
    run("within_taxon/publication.py")
else: run("tools/verify_release.py", *rest)

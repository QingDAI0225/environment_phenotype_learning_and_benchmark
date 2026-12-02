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
p.add_argument("analysis", choices=("core", "taxonomy-oof", "rank-coverage", "gmm-pack", "gmm", "ont-test-time", "ont-subsets", "pacbio-panel", "pacbio-inputs", "pacbio-kraken", "pacbio", "figures", "depth-figures", "read-length-figure", "within-taxon", "verify"))
if sys.argv[1:2] and sys.argv[1] in ("core", "figures", "depth-figures"):
    a, rest = p.parse_args(sys.argv[1:2]), sys.argv[2:]
else:
    a, rest = p.parse_known_args()
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
if "BENCHMARK_WORKSPACE" in env: env.setdefault("PROJECT_ROOT", env["BENCHMARK_WORKSPACE"])
if a.analysis in ("figures", "within-taxon") and "WITHIN_TAXON_REPORT" in env:
    env["WITHIN_TAXON_REPORT"] = str(Path(env["WITHIN_TAXON_REPORT"]).expanduser().resolve())
if a.analysis in ("figures", "read-length-figure") and "READ_LENGTH_WORK" in env:
    env["READ_LENGTH_WORK"] = str(Path(env["READ_LENGTH_WORK"]).expanduser().resolve())
def run(relative, *args, cwd=ROOT):
    subprocess.run([sys.executable, str(ROOT / relative), *args], cwd=cwd, env=env, check=True)
if a.analysis == "core":
    core_parser = argparse.ArgumentParser(
        prog="reproduce.py core",
        description="Build Table 1 and the confusion matrices from held-out ONT predictions.",
        epilog=("For taxonomy elastic net, taxonomy ABMIL and K-means with XGBoost, supply "
                "all six folds or a complete pooled table. If fold outputs are present, "
                "all six are required."),
    )
    core_parser.parse_args(rest)
    workspace = Path(env.get("BENCHMARK_WORKSPACE") or env.get("PROJECT_ROOT") or ROOT.parents[1]).resolve()
    env["BENCHMARK_WORKSPACE"] = str(workspace)
    run("evaluation/build_taxonomy_oof.py", "--allow-pooled")
    run("evaluation/summarize_ont_benchmark.py")
    run("evaluation/summarize_core_oof_confusion.py")
    run("evaluation/export_table_1.py")
elif a.analysis == "taxonomy-oof": run("evaluation/build_taxonomy_oof.py", *rest)
elif a.analysis == "rank-coverage": run("evaluation/build_classification_coverage.py", *rest)
elif a.analysis == "gmm-pack": run("gmm_soft_assignment/mixture_model/prepare_packed_embeddings.py", *rest)
elif a.analysis == "gmm": run("gmm_soft_assignment/depth_models/run_matched.py", *rest)
elif a.analysis == "ont-test-time": run("evaluation/test_time_saturation/aggregate.py", *rest)
elif a.analysis == "ont-subsets": run("shared/prepare_ont_subsets.py", *rest)
elif a.analysis == "pacbio-kraken": run("pacbio_validation/external_test/classify_fragments.py", *rest)
elif a.analysis == "pacbio-panel": run("pacbio_validation/external_test/build_evaluation_groups.py", *rest)
elif a.analysis == "pacbio-inputs": run("pacbio_validation/external_test/prepare_panel.py", *rest)
elif a.analysis == "pacbio": run("pacbio_validation/scripts/external_benchmark/run.py", *rest, cwd=Path.cwd())
elif a.analysis in ("figures", "depth-figures"):
    figure_parser = argparse.ArgumentParser(prog=f"reproduce.py {a.analysis}")
    figure_parser.add_argument("--output-dir", type=Path,
                               default=ROOT.parent / "paper_figures" if a.analysis == "figures" else None)
    inputs = figure_parser.add_mutually_exclusive_group()
    inputs.add_argument("--pacbio-scores", type=Path, metavar="DIR",
                        help="Directory containing matched_depth and test_time score reports")
    inputs.add_argument("--pacbio-summaries", type=Path, nargs=2, metavar=("MATCHED_TSV", "TEST_TIME_TSV"),
                        help="Summary tables from depth-matched and reduced-test-depth evaluation")
    args = figure_parser.parse_args(rest)
    if args.output_dir:
        env["FIGURE_OUTPUT_DIR"] = str(args.output_dir.expanduser().resolve())
    summaries = args.pacbio_summaries
    if args.pacbio_scores:
        summaries = [args.pacbio_scores / protocol / "summary.tsv" for protocol in ("matched_depth", "test_time")]
    depth_args = ["--pacbio-summaries", *(path.expanduser().resolve() for path in summaries)] if summaries else []
    run("figures/plot_depth_figures.py", *depth_args)
    if a.analysis == "figures":
        run("figures/plot_within_taxon.py")
        run("figures/plot_read_length.py")
elif a.analysis == "read-length-figure":
    if rest: p.error("read-length-figure takes no extra arguments")
    run("figures/plot_read_length.py")
elif a.analysis == "within-taxon":
    if rest: p.error("within-taxon takes no extra arguments")
    run("figures/plot_within_taxon.py")
else: run("tools/verify_release.py", *rest)

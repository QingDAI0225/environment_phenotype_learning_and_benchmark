#!/usr/bin/env python3
"""Collect the accepted, compact manuscript inputs and rendered outputs."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

from build_manuscript_results import CLASSES, load_ten_seed, read_tsv, sha256
from plot_depth_figures import FORMATS, ONT_STEM, PACBIO_STEM, main as plot_depth_figures

PACKAGE = Path(__file__).resolve().parents[1]
PROJECT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(PACKAGE.parents[1])))
DATA = PROJECT / "embedding_results/method_benchmark_data_20260503"
ANALYSES = DATA / "analyses"
OUT = PACKAGE / "manuscript_outputs"
PROVENANCE = PACKAGE / "manuscript_outputs/tables/core_main_table_current.provenance.json"


def source_label(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return path.name


def publication_bytes(source: Path, destination: Path) -> bytes:
    data = source.read_bytes()
    if source.suffix not in {".json", ".tsv", ".txt", ".tex", ".svg", ".md"}:
        return data
    text = data.decode("utf-8")
    text = text.replace(str(PROJECT) + "/", "")
    text = re.sub(r"git_export/[^/]+/", f"git_export/{PACKAGE.name}/", text)
    private_mounts = tuple("/" + name + "/" for name in ("work", "cwork", "hpc"))
    if any(prefix in text for prefix in private_mounts):
        raise ValueError(f"Private absolute path in publication result: {source_label(source)}")
    return text.encode("utf-8")


def copy_result(source: Path, destination: Path, records: list[dict], category: str,
                expected: str | None = None) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    digest = sha256(source)
    if expected is not None and digest != expected:
        raise ValueError(f"Source hash changed: {source}")
    target = OUT / destination
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(publication_bytes(source, destination))
    records.append({"category": category, "file": str(destination), "sha256": sha256(target),
                    "bytes": target.stat().st_size, "source": source_label(source)})


def main() -> None:
    provenance = json.loads(PROVENANCE.read_text())
    records: list[dict] = []
    genus_manifest = OUT / "model_results/taxonomy_abmil_genus_provenance.json"
    if genus_manifest.is_file():
        records.append({"category": "saved_model_provenance",
                        "file": str(genus_manifest.relative_to(OUT)),
                        "sha256": sha256(genus_manifest), "bytes": genus_manifest.stat().st_size,
                        "source": source_label(genus_manifest)})
    for name in (
        "core_main_table_current.tsv", "core_main_table_current.tex",
        "core_main_table_current.provenance.json",
        "core_oof_confusion_matrices_current.tsv",
    ):
        copy_result(PACKAGE / "manuscript_outputs/tables" / name, Path("tables") / name, records, "table")
    for name in ("core_main_table_overleaf.tsv", "core_main_table_overleaf.tex"):
        source = OUT / "tables" / name
        if not source.is_file():
            raise FileNotFoundError(source)
        records.append({"category": "table", "file": f"tables/{name}",
                        "sha256": sha256(source), "bytes": source.stat().st_size,
                        "source": source_label(source)})
    exact = OUT / "within_taxon"
    audit = json.loads((exact / "REPORT_AUDIT.json").read_text())
    if not audit["complete"] or audit["n_taxa"] != 9:
        raise ValueError("Incomplete exact-taxid result audit")
    for name, expected in audit["table_sha256"].items():
        copy_result(exact / name, Path("within_taxon") / name, records, "within_taxon", expected)
    for source in sorted(exact.iterdir()):
        if source.is_file() and source.name not in audit["table_sha256"]:
            copy_result(source, Path("within_taxon") / source.name, records, "within_taxon")
    for source in sorted((OUT / "tables").glob("within_taxon*")):
        copy_result(source, Path("tables") / source.name, records, "within_taxon")
    plot_depth_figures()
    for name in (
        "core_main_macro_f1_current.pdf", "core_main_macro_f1_current.png",
        "matched_retraining_fragment_depth_saturation_current.pdf",
        "matched_retraining_fragment_depth_saturation_current.png",
        "matched_retraining_fragment_depth_saturation_current.tsv",
        "test_time_fragment_depth_saturation_current.pdf",
        "test_time_fragment_depth_saturation_current.png",
        "test_time_fragment_depth_saturation_current.tsv",
        *(f"{stem}.{ext}" for stem in (ONT_STEM, PACBIO_STEM) for ext in FORMATS),
        "kraken2_rank_classified_fraction_by_environment.pdf",
        "kraken2_rank_classified_fraction_by_environment.png",
        "kraken2_rank_classified_fraction_by_environment.svg",
        "kraken2_rank_classified_fraction_by_environment.tsv",
        "within_taxon_accuracy_abc_current.pdf",
        "within_taxon_accuracy_abc_current.png",
        "within_taxon_accuracy_abc_current.svg",
        "within_taxon_accuracy_abc_current.tsv",
        "within_taxon_accuracy_abc_current.json",
    ):
        copy_result(PACKAGE / "manuscript_outputs/figures" / name, Path("figures") / name,
                    records, "figure")

    copied_sources: set[Path] = set()
    ten_seed_paths: list[Path] = []
    for method, sources in provenance["prediction_inputs"].items():
        for filename, expected in sources.items():
            source = Path(filename)
            if not source.is_absolute(): source = PROJECT / source
            if method == "Evo2 ABMIL (10 seeds)":
                if sha256(source) != expected:
                    raise ValueError(f"Ten-seed source hash changed: {source}")
                ten_seed_paths.append(source)
                continue
            if source in copied_sources:
                continue
            copied_sources.add(source)
            relative = source.relative_to(ANALYSES)
            copy_result(source, Path("model_results") / relative, records, "oof", expected)

    predictions = load_ten_seed(sorted(set(ten_seed_paths)))
    if len(predictions) != 150:
        raise ValueError("Expected 150 ten-seed out-of-fold predictions")
    ten_seed_out = OUT / "model_results/evo2_abmil_10seed_oof_predictions.tsv"
    ten_seed_out.parent.mkdir(parents=True, exist_ok=True)
    with ten_seed_out.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["sample_id", "outer_fold", "true_label"] + [f"prob_{c}" for c in CLASSES])
        for sample, (fold, label, probs) in sorted(predictions.items()):
            writer.writerow([sample, fold, label] + [format(float(p), ".17g") for p in probs])
    records.append({"category": "derived_oof", "file": str(ten_seed_out.relative_to(OUT)),
                    "sha256": sha256(ten_seed_out), "bytes": ten_seed_out.stat().st_size,
                    "source": "mean of the ten frozen seed predictions; source SHA values in main-table provenance"})

    for method, values in provenance["depth_inputs"].items():
        slug = method.lower().replace(" ", "_")
        if method == "Taxonomy family XGBoost":
            full_depth = next(row["macro_f1"] for row in
                              read_tsv(PACKAGE / "manuscript_outputs/tables/core_main_table_current.tsv")
                              if row["method"] == "Taxonomy family + XGBoost")
            directory = OUT / "matched_retraining" / slug
            directory.mkdir(parents=True, exist_ok=True)
            for kind in ("summary", "all_scores"):
                source = Path(values[kind])
                if not source.is_absolute(): source = PROJECT / source
                rows = read_tsv(source)
                key = "mean_macro_f1" if kind == "summary" else "macro_f1"
                selected = [row for row in rows if row["depth"] == "2000"]
                if len(selected) != 1:
                    raise ValueError(f"Expected one XGBoost 2000-depth {kind} row")
                selected[0][key] = full_depth
                destination = directory / source.name
                with destination.open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
                    writer.writeheader()
                    writer.writerows(rows)
                records.append({"category": "matched", "file": str(destination.relative_to(OUT)),
                                "sha256": sha256(destination), "bytes": destination.stat().st_size,
                                "source": f"{source}; 2000 endpoint from saved family XGBoost models"})
            marker = directory / "COMPLETE.json"
            marker.write_text(json.dumps({
                "schema_version": 1, "method": method,
                "lower_depth_source_complete_sha256": values["complete_sha256"],
                "full_depth_saved_model_manifest_sha256": sha256(
                    ANALYSES / "final_test_time_saturation_v1/RUN_MANIFEST.json"),
                "summary_sha256": sha256(directory / "summary.tsv"),
                "scores_sha256": sha256(directory / "all_scores.tsv")},
                indent=2, sort_keys=True) + "\n")
            records.append({"category": "matched", "file": str(marker.relative_to(OUT)),
                            "sha256": sha256(marker), "bytes": marker.stat().st_size,
                            "source": "current family XGBoost matched-depth assembly"})
            continue
        for kind in ("summary", "all_scores", "complete"):
            source = Path(values[kind])
            if not source.is_absolute(): source = PROJECT / source
            copy_result(source, Path("matched_retraining") / slug / source.name,
                        records, "matched", values[kind + "_sha256"])

    extras = {
        "model_results/seed_count_curve.tsv": ANALYSES / "environment_attention_optuna_expanded56_v2/embedding_seed10_saturation/seed_count_curve.tsv",
        "figures/seed_count_curve.pdf": ANALYSES / "environment_attention_optuna_expanded56_v2/embedding_seed10_saturation/seed_count_curve.pdf",
        "figures/seed_count_curve.png": ANALYSES / "environment_attention_optuna_expanded56_v2/embedding_seed10_saturation/seed_count_curve.png",
    }
    for dest, source in extras.items():
        copy_result(source, Path(dest), records, "supplementary")
    taxonomy = []
    for row in read_tsv(PACKAGE / "manuscript_outputs/tables/core_main_table_current.tsv"):
        if row["group"] != "Taxonomy":
            continue
        prefix, method = row["method"].split(" + ", 1)
        taxonomy.append({"method": "xgb" if method == "XGBoost" else method.lower().replace(" ", "_"),
                         "rank": prefix.split()[1],
                         **{key: row[key] for key in
                            ("n_outer_folds", "n_biosamples", "macro_f1", "fold_mean_macro_f1",
                             "macro_precision", "accuracy", "macro_auroc")}})
    if len(taxonomy) != 9:
        raise ValueError("Expected nine current taxonomy main-table rows")
    taxonomy_out = OUT / "model_results/taxonomy_fullpluspfp_main.tsv"
    with taxonomy_out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(taxonomy[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(taxonomy)
    records.append({"category": "derived_oof", "file": str(taxonomy_out.relative_to(OUT)),
                    "sha256": sha256(taxonomy_out), "bytes": taxonomy_out.stat().st_size,
                    "source": "current main-table taxonomy rows"})
    test_time = ANALYSES / "final_test_time_saturation_v1"
    test_time_manifest = json.loads((test_time / "RUN_MANIFEST.json").read_text())
    if not test_time_manifest["all_methods_complete"]:
        raise ValueError("Incomplete fixed-model test-time saturation")
    for fold in range(1, 7):
        key = str(fold)
        folder = test_time / "xgb" / f"outer_fold_{fold:02d}"
        expected = test_time_manifest["xgb_refit"]["folds"][key]
        complete = json.loads((folder / "COMPLETE.json").read_text())
        if complete["fitted_model_sha256"] != expected["model_sha256"]:
            raise ValueError(f"XGBoost model hash disagrees for fold {fold}")
        destination = Path("model_results/taxonomy_xgb_family_saved") / folder.name
        copy_result(folder / "fitted_model.joblib", destination / "fitted_model.joblib",
                    records, "saved_model", expected["model_sha256"])
        copy_result(folder / "COMPLETE.json", destination / "COMPLETE.json",
                    records, "saved_model_provenance")
    copy_result(test_time / "RUN_MANIFEST.json",
                Path("model_results/test_time_saturation_RUN_MANIFEST.json"),
                records, "saved_model_provenance")
    coverage_audit = ANALYSES / "taxonomy_pinned_kraken_reproduction_v1/classified_fraction/nested_coverage/NESTED_COVERAGE_AUDIT.json"
    copy_result(coverage_audit, Path("figures/kraken2_rank_classified_fraction_source_audit.json"), records, "figure_source")
    manifest = OUT / "RESULT_FILES.tsv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("category", "file", "sha256", "bytes", "source"), delimiter="\t")
        writer.writeheader()
        writer.writerows(sorted(records, key=lambda row: row["file"]))
    print(f"Collected {len(records)} files under {OUT}")


if __name__ == "__main__":
    main()

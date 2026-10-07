#!/usr/bin/env python3
"""Collect the accepted, compact manuscript inputs and rendered outputs."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

from build_manuscript_results import CLASSES, load_ten_seed, read_tsv, sha256

PACKAGE = Path(__file__).resolve().parents[1]
PROJECT = PACKAGE.parents[1]
DATA = PROJECT / "embedding_results/method_benchmark_data_20260503"
ANALYSES = DATA / "analyses"
OUT = PACKAGE / "manuscript_outputs"
PROVENANCE = PROJECT / "manuscript/tables/core_main_table_current.provenance.json"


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
    if destination == Path("challenging_panel/RUN_MANIFEST.json"):
        record = json.loads(text)
        record.pop("slurm_resource_overrides", None)
        text = json.dumps(record, indent=2, ensure_ascii=False) + "\n"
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
    ):
        copy_result(PROJECT / "manuscript/tables" / name, Path("tables") / name, records, "table")
    for name in ("core_main_table_overleaf.tsv", "core_main_table_overleaf.tex"):
        source = OUT / "tables" / name
        if not source.is_file():
            raise FileNotFoundError(source)
        records.append({"category": "table", "file": f"tables/{name}",
                        "sha256": sha256(source), "bytes": source.stat().st_size,
                        "source": source_label(source)})
    null_table_audit = PROJECT / "manuscript/tables/within_taxon_null_performance_current.json"
    if null_table_audit.is_file():
        null_audit = json.loads(null_table_audit.read_text())
        if null_audit["n_methods"] == 2:
            for name in ("within_taxon_null_performance_current.tsv",
                         "within_taxon_null_performance_current.tex",
                         "within_taxon_null_per_taxon_current.tsv"):
                source = PROJECT / "manuscript/tables" / name
                copy_result(source, Path("tables") / name, records, "table",
                            null_audit["outputs"][str(source)])
            copy_result(null_table_audit, Path("tables") / null_table_audit.name,
                        records, "table")
    composition_audit = PROJECT / "manuscript/tables/within_taxon_group_composition_current.json"
    if composition_audit.is_file():
        group_audit = json.loads(composition_audit.read_text())
        if group_audit["n_groups"] != 29 or group_audit["n_unique_candidate_reads"] != 32759:
            raise ValueError("Unexpected within-taxon group composition audit")
        for name, expected in (
            ("within_taxon_group_composition_current.tsv", group_audit["table_sha256"]),
            ("within_taxon_group_metadata_current.tsv", group_audit["metadata_table_sha256"]),
        ):
            copy_result(PROJECT / "manuscript/tables" / name, Path("tables") / name,
                        records, "within_taxon_group", expected)
        copy_result(composition_audit, Path("tables") / composition_audit.name,
                    records, "within_taxon_group")
    for name in (
        "core_main_macro_f1_current.pdf", "core_main_macro_f1_current.png",
        "matched_retraining_fragment_depth_saturation_current.pdf",
        "matched_retraining_fragment_depth_saturation_current.png",
        "matched_retraining_fragment_depth_saturation_current.tsv",
        "test_time_fragment_depth_saturation_current.pdf",
        "test_time_fragment_depth_saturation_current.png",
        "test_time_fragment_depth_saturation_current.tsv",
        "core_oof_confusion_matrices_current.pdf", "core_oof_confusion_matrices_current.png",
        "core_oof_confusion_matrices_current.tsv", "core_oof_confusion_matrices_current.json",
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
        copy_result(PROJECT / "manuscript/figures" / name, Path("figures") / name,
                    records, "figure")

    f1_audit = ANALYSES / "within_kraken_taxon_project_nested_v1/c_grid_decade_11pt_v1/joint_project_permutation/macro_f1_joint_null_5000/FINAL_AUDIT.json"
    if f1_audit.is_file() and json.loads(f1_audit.read_text())["complete"]:
        for model in ("evo2", "tnf"):
            for suffix in ("pdf", "png", "svg", "tsv", "json"):
                name = f"within_taxon_{model}_macro_f1_ab_current.{suffix}"
                copy_result(PROJECT / "manuscript/figures" / name, Path("figures") / name,
                            records, "figure")

    copied_sources: set[Path] = set()
    ten_seed_paths: list[Path] = []
    for method, sources in provenance["prediction_inputs"].items():
        for filename, expected in sources.items():
            source = Path(filename)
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
                              read_tsv(PROJECT / "manuscript/tables/core_main_table_current.tsv")
                              if row["method"] == "Taxonomy family + XGBoost")
            directory = OUT / "matched_retraining" / slug
            directory.mkdir(parents=True, exist_ok=True)
            for kind in ("summary", "all_scores"):
                source = Path(values[kind])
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
            copy_result(source, Path("matched_retraining") / slug / source.name,
                        records, "matched", values[kind + "_sha256"])

    extras = {
        "model_results/fusion_main.tsv": ANALYSES / "final_fusion_2000_v1/genus/main_table_fusion_2000.tsv",
        "model_results/fusion_selected_strategies.tsv": ANALYSES / "final_fusion_2000_v1/genus/selected_strategies_2000.tsv",
        "model_results/seed_count_curve.tsv": ANALYSES / "environment_attention_optuna_expanded56_v2/embedding_seed10_saturation/seed_count_curve.tsv",
        "figures/seed_count_curve.pdf": ANALYSES / "environment_attention_optuna_expanded56_v2/embedding_seed10_saturation/seed_count_curve.pdf",
        "figures/seed_count_curve.png": ANALYSES / "environment_attention_optuna_expanded56_v2/embedding_seed10_saturation/seed_count_curve.png",
    }
    for dest, source in extras.items():
        copy_result(source, Path(dest), records, "supplementary")
    taxonomy = []
    for row in read_tsv(PROJECT / "manuscript/tables/core_main_table_current.tsv"):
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
    external = ANALYSES / "challenging_panel_current_v1"
    external_audit = external / "RESULTS_COMPLETE.json"
    if external_audit.is_file():
        audit = json.loads(external_audit.read_text())
        if audit["n_methods"] != 9 or audit["n_panel"] != 50 or audit["n_bioprojects"] != 15:
            raise ValueError("Incomplete external challenging-panel audit")
        for name in ("challenging_panel_current.tsv",
                     "challenging_panel_project_bootstrap_current.tsv",
                     "challenging_panel_lda_replications_current.tsv",
                     "challenging_panel_key_contrast_current.json"):
            copy_result(PROJECT / "manuscript/tables" / name, Path("tables") / name,
                        records, "external_table",
                        audit["summary_sha256"] if name == "challenging_panel_current.tsv" else None)
        for name in ("core_challenging_panel_shift_current.pdf",
                     "core_challenging_panel_shift_current.png"):
            copy_result(PROJECT / "manuscript/figures" / name, Path("figures") / name,
                        records, "external_figure",
                        audit["figure_sha256"] if name.endswith(".pdf") else None)
        copy_result(external / "RUN_MANIFEST.json", Path("challenging_panel/RUN_MANIFEST.json"),
                    records, "external_provenance")
        copy_result(external / "PANEL_READ_ALIGNMENT.json",
                    Path("challenging_panel/PANEL_READ_ALIGNMENT.json"),
                    records, "external_provenance")
        copy_result(external / "CORE_TAXONOMY_PARITY.json",
                    Path("challenging_panel/CORE_TAXONOMY_PARITY.json"),
                    records, "external_provenance")
        copy_result(external_audit, Path("challenging_panel/RESULTS_COMPLETE.json"),
                    records, "external_provenance")
        for relative in (
            "taxonomy/INPUTS.json", "taxonomy_jobs.tsv",
            "inputs/taxonomy_selections.json", "inputs/attention_selections.json",
            "inputs/embedding_baseline_selections.json",
            "inputs/evo2_abmil_3seed_adoption.json",
        ):
            copy_result(external / relative, Path("challenging_panel") / relative,
                        records, "external_provenance")
        for method, inputs in audit["inputs"].items():
            for kind in ("metrics", "predictions"):
                source = external / method / "ensemble" / f"{kind}.{'json' if kind == 'metrics' else 'tsv'}"
                copy_result(source, Path("challenging_panel") / method / source.name,
                            records, "external_prediction", inputs[f"{kind}_sha256"])
    project_audit_path = PROJECT / "manuscript/tables/challenging_panel_by_bioproject_current.json"
    if project_audit_path.is_file():
        project_audit = json.loads(project_audit_path.read_text())
        if project_audit["n_projects"] != 15 or project_audit["n_samples"] != 50 or len(project_audit["methods"]) != 9:
            raise ValueError("Incomplete external BioProject breakdown")
        for name in (
            "challenging_panel_by_bioproject_current.tsv",
            "challenging_panel_by_bioproject_counts_current.tsv",
            "challenging_panel_lda_replication_predictions_current.tsv",
            "challenging_panel_by_bioproject_current.tex",
        ):
            source = PROJECT / "manuscript/tables" / name
            copy_result(source, Path("tables") / name, records, "external_project_table",
                        project_audit["output_sha256"][str(source)])
        copy_result(project_audit_path, Path("tables") / project_audit_path.name,
                    records, "external_project_table")
    coverage_audit = ANALYSES / "taxonomy_pinned_kraken_reproduction_v1/classified_fraction/nested_coverage/NESTED_COVERAGE_AUDIT.json"
    copy_result(coverage_audit, Path("figures/kraken2_rank_classified_fraction_source_audit.json"), records, "figure_source")
    taxon = ANALYSES / "within_kraken_taxon_project_nested_v1/c_grid_decade_11pt_v1"
    for dest, rel in {
        "observed_audit.json": "FINAL_AUDIT.json",
        "c_selection_summary.tsv": "c_selection_summary.tsv",
        "permutation_5000_audit.json": "joint_project_permutation/extension_to_5000/EXTENSION_FINAL_AUDIT.json",
        "permutation_5000_global_test.tsv": "joint_project_permutation/extension_to_5000/global_test_5000.tsv",
        "permutation_5000_global_null.tsv": "joint_project_permutation/extension_to_5000/global_null_5000.tsv",
    }.items():
        copy_result(taxon / rel, Path("within_taxon") / dest, records, "within_taxon")
    tnf = taxon / "joint_project_permutation/tnf_joint_null_5000"
    tnf_audit = tnf / "FINAL_AUDIT.json"
    if tnf_audit.is_file():
        accepted = json.loads(tnf_audit.read_text())
        if not accepted["complete"] or accepted["representation"] != "tnf":
            raise ValueError("Incomplete TNF joint null audit")
        copy_result(tnf_audit, Path("within_taxon/tnf_permutation_5000_audit.json"),
                    records, "within_taxon")
        for name in ("global_test.tsv", "global_null.tsv"):
            copy_result(tnf / name, Path("within_taxon") / f"tnf_permutation_5000_{name}",
                        records, "within_taxon", accepted["outputs"][name])

    manifest = OUT / "RESULT_FILES.tsv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("category", "file", "sha256", "bytes", "source"), delimiter="\t")
        writer.writeheader()
        writer.writerows(sorted(records, key=lambda row: row["file"]))
    print(f"Collected {len(records)} files under {OUT}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "shared"))

from io_utils import (
    file_identities,
    read_tsv,
    sha256_file,
    stable_seed,
    verify_identity,
    write_json_immutable,
    write_tsv_immutable,
)
from method_benchmark_common import load_core_rows, shift0_files
from search_space import (
    PCA_DIMS,
    REPLICATION_SEED_INDICES,
    REPLICATION_TOP_K,
    complexity_key,
    candidate_from_params,
    suggest_candidate,
    total_trials_for,
    wave_sizes_for,
)
from splits import canonical_sample_rows, ensure_split_manifest, validate_sample_mapping


IMPLEMENTATION_FILES = (
    HERE / "workflow.py",
    HERE / "search_space.py",
    HERE / "run_unit.py",
    HERE / "run_array.slurm",
    HERE / "init.slurm",
    HERE / "submit.sh",
    HERE / "io_utils.py",
    HERE / "splits.py",
    HERE / "check_runtime.py",
    ROOT / "env_specs" / "attention_optuna_env.yml",
    ROOT / "attention_mil" / "run_nested_racing_trial.py",
    ROOT / "attention_mil" / "run_read_level_inference.py",
    ROOT / "attention_mil" / "flexible_encoder_model.py",
    ROOT / "taxonomy_attention_mil" / "run_nested_cv.py",
    ROOT / "taxonomy_attention_mil" / "model.py",
    ROOT / "shared" / "method_benchmark_common.py",
)


def build_embedding_asset_manifest(run_index: Path, output_path: Path) -> None:
    rows = load_core_rows(run_index)
    source_by_sample = {row["biosample_accession"]: row for row in rows}
    if len(source_by_sample) != len(rows):
        raise RuntimeError("Embedding run index contains duplicate biosamples")
    assets: list[dict[str, object]] = []
    for sample in canonical_sample_rows(rows):
        source = source_by_sample[sample["biosample_accession"]]
        files = shift0_files(Path(source["embedding_path_l20_frag4000"]), "L20")
        if len(files) != 2000:
            raise RuntimeError(
                f"Expected exactly 2000 shift0 L20 embeddings for {sample['biosample_accession']}, "
                f"observed {len(files)}"
            )
        for path in files:
            assets.append({
                "biosample_accession": sample["biosample_accession"],
                "run_accession": sample["run_accession"],
                "embedding_path": str(path.resolve()),
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            })
    if len(assets) != 300_000:
        raise RuntimeError(f"Expected 300000 embedding assets, observed {len(assets)}")
    write_tsv_immutable(output_path, assets)


def optuna_module():
    try:
        import optuna
    except ImportError as exc:
        raise RuntimeError("Optuna is required in the selected runtime environment") from exc
    return optuna


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_run(out_dir: Path) -> dict[str, object]:
    path = out_dir / "run_manifest.json"
    if not path.is_file():
        raise RuntimeError(f"Missing initialized run: {path}")
    payload = json.loads(path.read_text())
    for name, identity in payload["implementation"].items():
        verify_identity(identity, f"implementation {name}")
    for name, identity in payload["inputs"].items():
        verify_identity(identity, f"input {name}")
    bound_paths = {
        str(Path(str(identity["path"])).resolve())
        for identity in payload["inputs"].values()
    }
    if str(Path(str(payload["metadata"])).resolve()) not in bound_paths:
        raise RuntimeError("Run manifest metadata is not bound by input identities")
    split_manifest = str(Path(str(payload["split_manifest"])).resolve())
    if split_manifest not in bound_paths:
        raise RuntimeError("Canonical split manifest is not bound by input identities")
    if payload["modality"] == "embedding":
        run_index = str(Path(str(payload["embedding"]["run_index"])).resolve())
        if run_index not in bound_paths:
            raise RuntimeError("Embedding run index is not bound by input identities")
        asset_manifest = str(Path(str(payload["embedding"]["asset_manifest"])).resolve())
        if asset_manifest not in bound_paths:
            raise RuntimeError("Embedding asset manifest is not bound by input identities")
    current_software = {
        "python": sys.version,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "torch": torch.__version__,
        "optuna": optuna_module().__version__,
    }
    if payload.get("software") != current_software:
        raise RuntimeError(
            f"Software identity mismatch: expected={payload.get('software')} observed={current_software}"
        )
    database = out_dir / "study.sqlite3"
    if database.is_file():
        study = optuna_module().load_study(
            study_name=str(payload["study_name"]),
            storage=f"sqlite:///{database.resolve()}",
        )
        if study.user_attrs.get("run_manifest_sha256") != sha256_file(path):
            raise RuntimeError("Run manifest does not match the immutable Optuna study identity")
    return payload


def study_for(out_dir: Path, run: dict[str, object], wave_index: int):
    optuna = optuna_module()
    wave_sizes = tuple(int(value) for value in run["selection_protocol"]["waves"])
    sampler = optuna.samplers.TPESampler(
        seed=int(run["sampler_seed"]) + 1009 * wave_index,
        n_startup_trials=wave_sizes[0],
        multivariate=True,
        group=True,
        constant_liar=True,
    )
    study = optuna.create_study(
        study_name=str(run["study_name"]),
        storage=f"sqlite:///{(out_dir / 'study.sqlite3').resolve()}",
        sampler=sampler,
        direction="maximize",
        load_if_exists=True,
    )
    manifest_hash = sha256_file(out_dir / "run_manifest.json")
    recorded_hash = study.user_attrs.get("run_manifest_sha256")
    if recorded_hash is None:
        study.set_user_attr("run_manifest_sha256", manifest_hash)
    elif recorded_hash != manifest_hash:
        raise RuntimeError(
            "Optuna study is bound to a different immutable run manifest"
        )
    return study


def command_init(args: argparse.Namespace) -> None:
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):
        raise RuntimeError(f"Initialization requires an empty output directory: {out_dir}")
    metadata_rows = read_tsv(args.metadata.resolve())
    canonical_sample_rows(metadata_rows)
    ensure_split_manifest(args.split_manifest.resolve(), metadata_rows)
    inputs = [args.metadata.resolve(), args.split_manifest.resolve()]
    wave_sizes = wave_sizes_for(args.modality)
    total_trials = total_trials_for(args.modality)
    payload: dict[str, object] = {
        "schema_version": 2,
        "created_at": utc_now(),
        "modality": args.modality,
        "outer_fold": args.outer_fold,
        "metadata": str(args.metadata.resolve()),
        "split_manifest": str(args.split_manifest.resolve()),
        "primary_seed": args.primary_seed,
        "sampler_seed": args.sampler_seed,
        "study_name": f"environment_{args.modality}_outer{args.outer_fold:02d}",
        "class_probability_order": ["Freshwater", "Gut", "Marine", "Soil", "Wastewater"],
        "software": {
            "python": sys.version,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
            "optuna": optuna_module().__version__,
        },
        "selection_protocol": {
            "primary_trials": total_trials,
            "waves": list(wave_sizes),
            "inner_folds": 5,
            "primary_top_k_for_replication": REPLICATION_TOP_K,
            "additional_seed_indices": list(REPLICATION_SEED_INDICES),
            "selection_estimator": "mean of 15 individual-model fold metrics",
            "selection_order": ["mean_macro_f1_desc", "mean_log_loss_asc", "complexity_asc"],
            "outer_estimator": "three fixed-epoch refits plus probability-mean ensemble",
        },
        "checkpoint_protocol": {
            "metric": "five-epoch smoothed macro-F1 then log loss",
            "max_epochs": 150,
            "minimum_selection_epoch": 15,
            "minimum_stopping_epoch": 25,
            "patience": 20,
            "refit_epoch": "median best epoch across 15 selected-candidate inner models",
        },
        "implementation": file_identities(IMPLEMENTATION_FILES),
    }
    if args.modality == "embedding":
        if args.run_index is None:
            raise RuntimeError("Embedding initialization requires --run-index")
        inputs.append(args.run_index.resolve())
        run_index_rows = load_core_rows(args.run_index.resolve())
        validate_sample_mapping(run_index_rows, read_tsv(args.split_manifest.resolve()))
        asset_manifest = (
            args.embedding_asset_manifest.resolve()
            if args.embedding_asset_manifest is not None
            else out_dir / "embedding_asset_manifest.tsv"
        )
        if not asset_manifest.is_file():
            build_embedding_asset_manifest(args.run_index.resolve(), asset_manifest)
        inputs.append(asset_manifest)
        payload["embedding"] = {
            "run_index": str(args.run_index.resolve()),
            "asset_manifest": str(asset_manifest.resolve()),
            "pca_choices": list(PCA_DIMS),
            "preprocessing": "per-read L2; training-only StandardScaler; optional training-only PCA",
            "reads_per_sample": 2000,
        }
    else:
        if args.reports_dir is None:
            raise RuntimeError("Taxonomy initialization requires --reports-dir")
        reports = sorted(args.reports_dir.resolve().glob("*.report.tsv"))
        expected_reports = {
            f"{row['biosample_accession']}.report.tsv" for row in canonical_sample_rows(metadata_rows)
        }
        observed_reports = {path.name for path in reports}
        if observed_reports != expected_reports:
            raise RuntimeError(
                "Kraken report sample panel differs from canonical metadata: "
                f"missing={sorted(expected_reports - observed_reports)} "
                f"unexpected={sorted(observed_reports - expected_reports)}"
            )
        inputs.extend(reports)
        payload["taxonomy"] = {
            "reports_dir": str(args.reports_dir.resolve()),
            "input_protocol": "all observed species in each training fold; no prevalence filtering or aggregate pseudo-taxa",
        }
    payload["inputs"] = file_identities(inputs)
    write_json_immutable(out_dir / "run_manifest.json", payload)
    study_for(out_dir, payload, 0)
    print(out_dir)


def command_build_assets(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    if output.is_file():
        print(output)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    build_embedding_asset_manifest(args.run_index.resolve(), output)
    print(output)


def completed_waves(out_dir: Path) -> list[Path]:
    return sorted(
        path.parent
        for path in (out_dir / "waves").glob("wave_*/COMPLETE.json")
    )


def trial_rows_from_waves(out_dir: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for wave_dir in completed_waves(out_dir):
        rows.extend(read_tsv(wave_dir / "trials.tsv"))
    return rows


def command_plan(args: argparse.Namespace) -> None:
    out_dir = args.out_dir.resolve()
    run = load_run(out_dir)
    if (out_dir / "replication_manifest.tsv").is_file():
        print(out_dir / "replication_manifest.tsv")
        return
    finished = completed_waves(out_dir)
    wave_index = len(finished)
    wave_sizes = tuple(int(value) for value in run["selection_protocol"]["waves"])
    if wave_index >= len(wave_sizes):
        make_replication_plan(out_dir, run)
        print(out_dir / "replication_manifest.tsv")
        return
    wave_dir = out_dir / "waves" / f"wave_{wave_index + 1:02d}"
    committed = wave_dir / "PLAN_COMPLETE.json"
    if committed.is_file():
        print(wave_dir / "tasks.tsv")
        return
    wave_dir.mkdir(parents=True, exist_ok=True)
    study = study_for(out_dir, run, wave_index)
    trial_rows: list[dict[str, object]] = []
    task_rows: list[dict[str, object]] = []
    for slot in range(wave_sizes[wave_index]):
        recovered = [
            trial
            for trial in study.trials
            if trial.user_attrs.get("wave_index") == wave_index + 1
            and trial.user_attrs.get("proposal_slot") == slot
            and trial.state.name in {"RUNNING", "COMPLETE"}
        ]
        if len(recovered) > 1:
            raise RuntimeError(f"Multiple live Optuna trials for wave={wave_index + 1} slot={slot}")
        trial = recovered[0] if recovered else study.ask()
        if not recovered:
            trial.set_user_attr("wave_index", wave_index + 1)
            trial.set_user_attr("proposal_slot", slot)
            candidate = suggest_candidate(trial, str(run["modality"]))
        else:
            try:
                candidate = candidate_from_params(
                    dict(trial.params), str(run["modality"])
                )
            except (KeyError, TypeError, ValueError):
                if trial.state.name != "RUNNING":
                    raise
                study.tell(trial.number, state=optuna_module().trial.TrialState.FAIL)
                trial = study.ask()
                trial.set_user_attr("wave_index", wave_index + 1)
                trial.set_user_attr("proposal_slot", slot)
                candidate = suggest_candidate(trial, str(run["modality"]))
        candidate_json = json.dumps(candidate, sort_keys=True, separators=(",", ":"))
        output_dir = wave_dir / "units" / f"trial_{trial.number:03d}"
        trial_rows.append({
            "trial_number": trial.number,
            "wave": wave_index + 1,
            "proposal_slot": slot,
            "candidate_json": candidate_json,
        })
        task_rows.append({
            "task_id": slot + 1,
            "stage": "primary",
            "trial_number": trial.number,
            "seed_index": 1,
            "seed": stable_seed(run["primary_seed"], "model_seed", 1),
            "candidate_json": candidate_json,
            "output_dir": str(output_dir.resolve()),
        })
    write_tsv_immutable(wave_dir / "trials.tsv", trial_rows)
    write_tsv_immutable(wave_dir / "tasks.tsv", task_rows)
    write_json_immutable(
        committed,
        {
            "schema_version": 1,
            "run_manifest_sha256": sha256_file(out_dir / "run_manifest.json"),
            "trials_sha256": sha256_file(wave_dir / "trials.tsv"),
            "tasks_sha256": sha256_file(wave_dir / "tasks.tsv"),
        },
    )
    print(wave_dir / "tasks.tsv")


def verified_summary(
    output_dir: Path,
    expected_task: dict[str, str] | None = None,
    task_manifest: Path | None = None,
) -> dict[str, object]:
    complete_path = output_dir / "COMPLETE.json"
    summary_path = output_dir / "summary.json"
    if not complete_path.is_file() or not summary_path.is_file():
        raise RuntimeError(f"Incomplete unit: {output_dir}")
    complete = json.loads(complete_path.read_text())
    if complete["summary_sha256"] != sha256_file(summary_path):
        raise RuntimeError(f"Unit summary hash mismatch: {summary_path}")
    for name, expected in complete["artifacts"].items():
        artifact = output_dir / name
        if not artifact.is_file() or sha256_file(artifact) != expected:
            raise RuntimeError(f"Unit artifact hash mismatch: {artifact}")
    summary = json.loads(summary_path.read_text())
    if expected_task is not None:
        expected = {
            "stage": expected_task["stage"],
            "trial_number": int(expected_task["trial_number"]),
            "seed_index": int(expected_task["seed_index"]),
            "candidate": json.loads(expected_task["candidate_json"]),
        }
        observed = {key: summary.get(key) for key in expected}
        if observed != expected:
            raise RuntimeError(
                f"Unit identity mismatch for {output_dir}: expected={expected} observed={observed}"
            )
    if task_manifest is not None:
        expected_hash = sha256_file(task_manifest)
        if complete.get("task_manifest_sha256") != expected_hash:
            raise RuntimeError(f"Unit task-manifest identity mismatch: {output_dir}")
    return summary


def command_finalize_wave(args: argparse.Namespace) -> None:
    out_dir = args.out_dir.resolve()
    run = load_run(out_dir)
    unfinished = [
        path.parent
        for path in sorted((out_dir / "waves").glob("wave_*/PLAN_COMPLETE.json"))
        if not (path.parent / "COMPLETE.json").is_file()
    ]
    if len(unfinished) != 1:
        raise RuntimeError(f"Expected one unfinished wave, observed {unfinished}")
    wave_dir = unfinished[0]
    tasks = read_tsv(wave_dir / "tasks.tsv")
    study = study_for(out_dir, run, int(wave_dir.name.split("_")[-1]) - 1)
    result_rows: list[dict[str, object]] = []
    for row in tasks:
        summary = verified_summary(
            Path(row["output_dir"]), row, wave_dir / "tasks.tsv"
        )
        trial_number = int(row["trial_number"])
        frozen = next(trial for trial in study.trials if trial.number == trial_number)
        if frozen.state.name == "RUNNING":
            study.tell(trial_number, float(summary["mean_macro_f1"]))
        elif frozen.state.name == "COMPLETE":
            if abs(float(frozen.value) - float(summary["mean_macro_f1"])) > 1e-12:
                raise RuntimeError(
                    f"Recovered Optuna value mismatch for trial {trial_number}"
                )
        else:
            raise RuntimeError(f"Unexpected Optuna trial state: {frozen.state}")
        result_rows.append({
            **row,
            "mean_macro_f1": summary["mean_macro_f1"],
            "mean_log_loss": summary["mean_log_loss"],
            "mean_best_epoch": summary["mean_best_epoch"],
        })
    write_tsv_immutable(wave_dir / "results.tsv", result_rows)
    write_json_immutable(
        wave_dir / "COMPLETE.json",
        {
            "schema_version": 1,
            "results_sha256": sha256_file(wave_dir / "results.tsv"),
            "n_trials": len(result_rows),
        },
    )
    total_trials = int(run["selection_protocol"]["primary_trials"])
    if len(trial_rows_from_waves(out_dir)) == total_trials:
        make_replication_plan(out_dir, run)
    print(wave_dir)


def primary_ranked(out_dir: Path, run: dict[str, object]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for wave_dir in completed_waves(out_dir):
        for row in read_tsv(wave_dir / "results.tsv"):
            candidate = json.loads(row["candidate_json"])
            rows.append({
                **row,
                "mean_macro_f1": float(row["mean_macro_f1"]),
                "mean_log_loss": float(row["mean_log_loss"]),
                "complexity_key": json.dumps(complexity_key(str(run["modality"]), candidate)),
            })
    rows.sort(
        key=lambda row: (
            -float(row["mean_macro_f1"]),
            float(row["mean_log_loss"]),
            complexity_key(str(run["modality"]), json.loads(str(row["candidate_json"]))),
            int(row["trial_number"]),
        )
    )
    return rows


def make_replication_plan(out_dir: Path, run: dict[str, object]) -> None:
    path = out_dir / "replication_manifest.tsv"
    if path.is_file():
        return
    ranked = primary_ranked(out_dir, run)
    total_trials = int(run["selection_protocol"]["primary_trials"])
    if len(ranked) != total_trials:
        raise RuntimeError(f"Expected {total_trials} primary trials, observed {len(ranked)}")
    write_tsv_immutable(out_dir / "primary_trial_summary.tsv", ranked)
    tasks: list[dict[str, object]] = []
    for rank, primary in enumerate(ranked[:REPLICATION_TOP_K], start=1):
        for seed_index in REPLICATION_SEED_INDICES:
            tasks.append({
                "task_id": len(tasks) + 1,
                "stage": "replication",
                "primary_rank": rank,
                "trial_number": primary["trial_number"],
                "seed_index": seed_index,
                "seed": stable_seed(run["primary_seed"], "model_seed", seed_index),
                "candidate_json": primary["candidate_json"],
                "output_dir": str(
                    (out_dir / "replication" / f"trial_{int(primary['trial_number']):03d}" / f"seed_{seed_index}").resolve()
                ),
            })
    write_tsv_immutable(path, tasks)
    write_json_immutable(
        out_dir / "REPLICATION_PLAN_COMPLETE.json",
        {
            "schema_version": 1,
            "primary_summary_sha256": sha256_file(out_dir / "primary_trial_summary.tsv"),
            "replication_manifest_sha256": sha256_file(path),
        },
    )


def collect_inner_rows(
    output_dir: Path, task: dict[str, str], task_manifest: Path
) -> list[dict[str, str]]:
    verified_summary(output_dir, task, task_manifest)
    path = output_dir / "inner_fold_metrics.tsv"
    if not path.is_file():
        raise RuntimeError(f"Missing inner fold metrics: {path}")
    return read_tsv(path)


def command_aggregate_replication(args: argparse.Namespace) -> None:
    out_dir = args.out_dir.resolve()
    run = load_run(out_dir)
    primary = primary_ranked(out_dir, run)[:REPLICATION_TOP_K]
    rep_tasks = read_tsv(out_dir / "replication_manifest.tsv")
    aggregate_rows: list[dict[str, object]] = []
    for rank, candidate_row in enumerate(primary, start=1):
        trial_number = int(candidate_row["trial_number"])
        primary_task = next(
            row
            for wave in completed_waves(out_dir)
            for row in read_tsv(wave / "tasks.tsv")
            if int(row["trial_number"]) == trial_number
        )
        model_rows: list[dict[str, str]] = []
        primary_manifest = next(
            wave / "tasks.tsv"
            for wave in completed_waves(out_dir)
            if any(
                int(row["trial_number"]) == trial_number
                for row in read_tsv(wave / "tasks.tsv")
            )
        )
        model_rows.extend(
            collect_inner_rows(
                Path(primary_task["output_dir"]), primary_task, primary_manifest
            )
        )
        for task in rep_tasks:
            if int(task["trial_number"]) == trial_number:
                model_rows.extend(
                    collect_inner_rows(
                        Path(task["output_dir"]),
                        task,
                        out_dir / "replication_manifest.tsv",
                    )
                )
        if len(model_rows) != 15:
            raise RuntimeError(
                f"Trial {trial_number} requires 15 fold-model results, observed {len(model_rows)}"
            )
        candidate = json.loads(candidate_row["candidate_json"])
        aggregate_rows.append({
            "replicated_rank": rank,
            "trial_number": trial_number,
            "candidate_json": candidate_row["candidate_json"],
            "primary_seed_mean_macro_f1": candidate_row["mean_macro_f1"],
            "three_seed_mean_macro_f1": float(np.mean([float(row["macro_f1"]) for row in model_rows])),
            "three_seed_sd_macro_f1": float(np.std([float(row["macro_f1"]) for row in model_rows], ddof=1)),
            "three_seed_mean_log_loss": float(np.mean([float(row["log_loss"]) for row in model_rows])),
            "selected_refit_epoch": int(np.rint(np.median([int(row["best_epoch"]) for row in model_rows]))),
            "three_seed_mean_best_epoch": float(np.mean([int(row["best_epoch"]) for row in model_rows])),
            "complexity_key": json.dumps(complexity_key(str(run["modality"]), candidate)),
        })
    aggregate_rows.sort(
        key=lambda row: (
            -float(row["three_seed_mean_macro_f1"]),
            float(row["three_seed_mean_log_loss"]),
            complexity_key(str(run["modality"]), json.loads(str(row["candidate_json"]))),
            int(row["trial_number"]),
        )
    )
    write_tsv_immutable(out_dir / "seed_replicated_candidate_summary.tsv", aggregate_rows)
    selected = aggregate_rows[0]
    write_json_immutable(out_dir / "selected_candidate.json", selected)
    tasks = []
    for seed_index in (1, 2, 3):
        tasks.append({
            "task_id": seed_index,
            "stage": "final",
            "trial_number": selected["trial_number"],
            "seed_index": seed_index,
            "seed": stable_seed(run["primary_seed"], "model_seed", seed_index),
            "selected_refit_epoch": selected["selected_refit_epoch"],
            "candidate_json": selected["candidate_json"],
            "output_dir": str((out_dir / "final_refit" / f"seed_{seed_index}").resolve()),
        })
    write_tsv_immutable(out_dir / "final_refit_manifest.tsv", tasks)
    print(out_dir / "final_refit_manifest.tsv")


def command_aggregate_final(args: argparse.Namespace) -> None:
    out_dir = args.out_dir.resolve()
    load_run(out_dir)
    tasks = read_tsv(out_dir / "final_refit_manifest.tsv")
    prediction_sets = []
    single_seed_rows: list[dict[str, object]] = []
    attention_rows: list[dict[str, object]] = []
    for task in tasks:
        summary = verified_summary(
            Path(task["output_dir"]), task, out_dir / "final_refit_manifest.tsv"
        )
        single_seed_rows.append({
            "seed_index": task["seed_index"],
            "seed": task["seed"],
            "accuracy": summary["accuracy"],
            "macro_f1": summary["macro_f1"],
            "macro_auroc": summary["macro_auroc"],
            "log_loss": summary["log_loss"],
        })
        prediction_sets.append(read_tsv(Path(task["output_dir"]) / "outer_predictions.tsv"))
        diagnostic_path = Path(task["output_dir"]) / "attention_diagnostics.tsv"
        if diagnostic_path.is_file():
            for row in read_tsv(diagnostic_path):
                attention_rows.append({
                    "seed_index": task["seed_index"],
                    "sample_id": row.get("sample_id", row.get("biosample_accession", "")),
                    "environment": row.get("environment", row.get("true_label", "")),
                    "split_role": row.get("split_role", row.get("split", "")),
                    "n_instances": row.get("n_instances", row.get("valid_read_count", "")),
                    "attention_entropy": row["attention_entropy"],
                    "attention_n_eff_entropy": row.get(
                        "attention_perplexity", row.get("effective_num_reads", "")
                    ),
                    "attention_n_eff_inverse_simpson": row.get(
                        "n_eff_inverse_simpson", ""
                    ),
                    "top1_attention_mass": row.get(
                        "top1_attention_mass", row.get("attention_top1_weight", "")
                    ),
                })
    sample_ids = [[row["sample_id"] for row in rows] for rows in prediction_sets]
    if any(ids != sample_ids[0] for ids in sample_ids[1:]):
        raise RuntimeError("Outer prediction sample order differs across seeds")
    true_labels = [[row["true_label"] for row in rows] for rows in prediction_sets]
    if any(labels != true_labels[0] for labels in true_labels[1:]):
        raise RuntimeError("Outer prediction labels differ across seeds")
    sys.path.insert(0, str(ROOT / "taxonomy_attention_mil"))
    from run_nested_cv import ENVIRONMENTS, ENV_TO_INDEX, metrics  # noqa: PLC0415

    probability_fields = [f"prob_{environment}" for environment in ENVIRONMENTS]
    expected_probability_fields = set(probability_fields)
    for seed_rows in prediction_sets:
        for row in seed_rows:
            observed = {key for key in row if key.startswith("prob_")}
            if observed != expected_probability_fields:
                raise RuntimeError(
                    "Probability columns do not match declared class order: "
                    f"expected={sorted(expected_probability_fields)} observed={sorted(observed)}"
                )
    ensemble_rows: list[dict[str, object]] = []
    for index, sample_id in enumerate(sample_ids[0]):
        base = prediction_sets[0][index]
        probabilities = np.asarray(
            [[float(rows[index][field]) for field in probability_fields] for rows in prediction_sets]
        )
        if not np.isfinite(probabilities).all() or not np.allclose(
            probabilities.sum(axis=1), 1.0, atol=1e-5
        ):
            raise RuntimeError(f"Invalid class probabilities for sample {sample_id}")
        mean_probability = probabilities.mean(axis=0)
        ensemble_rows.append({
            "sample_id": sample_id,
            "true_label": base["true_label"],
            "predicted_label": probability_fields[int(mean_probability.argmax())].removeprefix("prob_"),
            **{field: float(mean_probability[j]) for j, field in enumerate(probability_fields)},
        })
    write_tsv_immutable(out_dir / "outer_ensemble_predictions.tsv", ensemble_rows)
    # Metrics are calculated by the same helper used by the training runtimes.
    labels = np.asarray([ENV_TO_INDEX[row["true_label"]] for row in ensemble_rows])
    probabilities = np.asarray(
        [[float(row[field]) for field in probability_fields] for row in ensemble_rows]
    )
    result = metrics(labels, probabilities)
    single_f1 = np.asarray([float(row["macro_f1"]) for row in single_seed_rows])
    result.update({
        "single_seed_macro_f1_mean": float(single_f1.mean()),
        "single_seed_macro_f1_sd": float(single_f1.std(ddof=1)),
        "single_seed_macro_f1_se": float(single_f1.std(ddof=1) / np.sqrt(len(single_f1))),
    })
    write_tsv_immutable(out_dir / "outer_single_seed_metrics.tsv", single_seed_rows)
    if attention_rows:
        write_tsv_immutable(out_dir / "attention_diagnostics_by_seed.tsv", attention_rows)
        by_sample: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in attention_rows:
            by_sample[str(row["sample_id"])].append(row)
        attention_summary = []
        for sample_id, rows in sorted(by_sample.items()):
            if len(rows) != 3:
                raise RuntimeError(
                    f"Expected three attention diagnostics for {sample_id}, observed {len(rows)}"
                )
            entropy = np.asarray([float(row["attention_entropy"]) for row in rows])
            n_eff = np.asarray([float(row["attention_n_eff_entropy"]) for row in rows])
            top1 = np.asarray([float(row["top1_attention_mass"]) for row in rows])
            attention_summary.append({
                "sample_id": sample_id,
                "environment": rows[0]["environment"],
                "split_role": rows[0]["split_role"],
                "n_instances": rows[0]["n_instances"],
                "attention_entropy_mean": float(entropy.mean()),
                "attention_entropy_sd": float(entropy.std(ddof=1)),
                "attention_n_eff_entropy_mean": float(n_eff.mean()),
                "attention_n_eff_entropy_sd": float(n_eff.std(ddof=1)),
                "top1_attention_mass_mean": float(top1.mean()),
                "top1_attention_mass_sd": float(top1.std(ddof=1)),
            })
        write_tsv_immutable(out_dir / "attention_diagnostics_three_seed.tsv", attention_summary)
    write_json_immutable(out_dir / "outer_ensemble_metrics.json", result)
    write_json_immutable(
        out_dir / "COMPLETE.json",
        {
            "schema_version": 1,
            "run_manifest_sha256": sha256_file(out_dir / "run_manifest.json"),
            "selected_candidate_sha256": sha256_file(out_dir / "selected_candidate.json"),
            "final_refit_manifest_sha256": sha256_file(out_dir / "final_refit_manifest.tsv"),
            "outer_predictions_sha256": sha256_file(out_dir / "outer_ensemble_predictions.tsv"),
            "outer_metrics_sha256": sha256_file(out_dir / "outer_ensemble_metrics.json"),
            "single_seed_metrics_sha256": sha256_file(out_dir / "outer_single_seed_metrics.tsv"),
            "attention_diagnostics_by_seed_sha256": (
                sha256_file(out_dir / "attention_diagnostics_by_seed.tsv")
                if attention_rows
                else None
            ),
            "attention_diagnostics_three_seed_sha256": (
                sha256_file(out_dir / "attention_diagnostics_three_seed.tsv")
                if attention_rows
                else None
            ),
        },
    )
    print(json.dumps(result, sort_keys=True))


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser()
    sub = root.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init")
    init.add_argument("--out-dir", type=Path, required=True)
    init.add_argument("--modality", choices=("embedding", "taxonomy"), required=True)
    init.add_argument("--outer-fold", type=int, choices=range(1, 7), required=True)
    init.add_argument("--metadata", type=Path, required=True)
    init.add_argument("--split-manifest", type=Path, required=True)
    init.add_argument("--run-index", type=Path)
    init.add_argument("--embedding-asset-manifest", type=Path)
    init.add_argument("--reports-dir", type=Path)
    init.add_argument("--primary-seed", type=int, default=1729)
    init.add_argument("--sampler-seed", type=int, default=271828)
    init.set_defaults(func=command_init)
    assets = sub.add_parser("build-assets")
    assets.add_argument("--run-index", type=Path, required=True)
    assets.add_argument("--output", type=Path, required=True)
    assets.set_defaults(func=command_build_assets)
    for name, func in (
        ("plan", command_plan),
        ("finalize-wave", command_finalize_wave),
        ("aggregate-replication", command_aggregate_replication),
        ("aggregate-final", command_aggregate_final),
    ):
        command = sub.add_parser(name)
        command.add_argument("--out-dir", type=Path, required=True)
        command.set_defaults(func=func)
    return root


def main() -> None:
    args = parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

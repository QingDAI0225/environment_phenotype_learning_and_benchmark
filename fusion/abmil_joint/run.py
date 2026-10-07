#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from torch.nn import functional as F

from common import (
    ENVIRONMENTS, ENV_TO_INDEX, PCA_CACHE_DIM, Candidate, atomic_json, cache_dir,
    candidate_dict, load_candidates, load_pca_cache, load_samples, make_taxonomy_bags,
    resolve_splits, sha256_file, stable_seed, verify_completion,
    verify_canonical_split_manifest,
    write_completion, write_pca_cache, write_tsv, build_vocabulary,
)
from model import TaxonomyEmbeddingAttentionMIL
from taxonomy_only import (
    TaxonomyOnlyAttentionMIL,
    load_taxonomy_candidates,
    taxonomy_candidate_dict,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prewarm", "inner", "refit"), required=True)
    parser.add_argument("--outer-fold", type=int, required=True, choices=range(1, 7))
    parser.add_argument("--task-index", type=int)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--reports-dir", type=Path, required=True)
    parser.add_argument("--packed-dir", type=Path, required=True)
    parser.add_argument("--candidate-panel", type=Path, required=True)
    parser.add_argument("--taxonomy-candidate-panel", type=Path, required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--pca-cache-dir", type=Path, required=True)
    parser.add_argument("--batch-size-samples", type=int, default=4)
    parser.add_argument("--taxonomy-batch-size-samples", type=int, default=16)
    parser.add_argument("--pca-fit-read-cap", type=int, default=50000)
    parser.add_argument("--seeds", default="1729,271828,314159")
    parser.add_argument("--top-k-attention", type=int, default=20)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    probabilities /= probabilities.sum(1, keepdims=True)
    predicted = probabilities.argmax(1)
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
        "macro_auroc": float(roc_auc_score(labels, probabilities, multi_class="ovr", average="macro")),
        "log_loss": float(log_loss(labels, probabilities, labels=np.arange(5))),
    }


def collate(taxonomy_bags: list[dict], transformed: np.ndarray, cache_map: dict[int, int], pca_dim: int, device: torch.device):
    width = max(len(bag["ids"]) for bag in taxonomy_bags)
    taxon_ids = torch.zeros((len(taxonomy_bags), width), dtype=torch.long, device=device)
    counts = torch.zeros((len(taxonomy_bags), width), dtype=torch.float32, device=device)
    mask = torch.zeros((len(taxonomy_bags), width), dtype=torch.bool, device=device)
    reads = []
    labels = []
    for index, bag in enumerate(taxonomy_bags):
        length = len(bag["ids"])
        taxon_ids[index, :length] = torch.as_tensor(bag["ids"], device=device)
        counts[index, :length] = torch.as_tensor(bag["counts"], device=device)
        mask[index, :length] = True
        row = bag["row"]
        reads.append(np.asarray(transformed[cache_map[int(row["sample_index"])]][:, :pca_dim]))
        labels.append(ENV_TO_INDEX[str(row["environment"])])
    return taxon_ids, counts, mask, torch.as_tensor(np.stack(reads), device=device), torch.as_tensor(labels, device=device)


def collate_taxonomy(taxonomy_bags: list[dict], device: torch.device):
    width = max(len(bag["ids"]) for bag in taxonomy_bags)
    taxon_ids = torch.zeros((len(taxonomy_bags), width), dtype=torch.long, device=device)
    counts = torch.zeros((len(taxonomy_bags), width), dtype=torch.float32, device=device)
    mask = torch.zeros((len(taxonomy_bags), width), dtype=torch.bool, device=device)
    labels = torch.empty(len(taxonomy_bags), dtype=torch.long, device=device)
    for index, bag in enumerate(taxonomy_bags):
        length = len(bag["ids"])
        taxon_ids[index, :length] = torch.as_tensor(bag["ids"], device=device)
        counts[index, :length] = torch.as_tensor(bag["counts"], device=device)
        mask[index, :length] = True
        labels[index] = ENV_TO_INDEX[str(bag["row"]["environment"])]
    return taxon_ids, counts, mask, labels


def make_model(candidate: Candidate, n_taxa: int, device: torch.device) -> TaxonomyEmbeddingAttentionMIL:
    return TaxonomyEmbeddingAttentionMIL(
        n_taxa=n_taxa, pca_dim=candidate.pca_dim, taxon_dim=candidate.taxon_dim,
        taxon_attention_dim=candidate.taxon_attention_dim, taxon_attention_type=candidate.taxon_attention_type,
        read_dim=candidate.read_dim, read_layers=candidate.read_layers,
        read_residual=bool(candidate.read_residual), read_layer_norm=bool(candidate.read_layer_norm),
        read_attention_dim=candidate.read_attention_dim, read_attention_type=candidate.read_attention_type,
        fusion_head=candidate.fusion_head, fusion_hidden_dim=candidate.fusion_hidden_dim,
        n_classes=5, dropout=candidate.dropout,
    ).to(device)


def predict(model, bags, transformed, cache_map, candidate, device, return_attention=False):
    model.eval(); fused_rows = []; tax_rows = []; read_rows = []; tax_attention = []; read_attention = []
    with torch.inference_mode():
        for start in range(0, len(bags), 8):
            batch = bags[start:start + 8]
            values = collate(batch, transformed, cache_map, candidate.pca_dim, device)
            fused, tax, read, tax_w, read_w = model(*values[:4])
            fused_rows.extend(torch.softmax(fused, -1).cpu().numpy())
            tax_rows.extend(torch.softmax(tax, -1).cpu().numpy()); read_rows.extend(torch.softmax(read, -1).cpu().numpy())
            if return_attention:
                tax_attention.extend(tax_w[i, :len(bag["ids"])].cpu().numpy() for i, bag in enumerate(batch))
                read_attention.extend(read_w.cpu().numpy())
    output = (np.asarray(fused_rows), np.asarray(tax_rows), np.asarray(read_rows))
    return output + ((tax_attention, read_attention),) if return_attention else output


def train(train_bags, eval_bags, transformed, cache_map, candidate, seed, batch_size, device):
    set_seed(seed); model = make_model(candidate, max(int(bag["ids"].max()) for bag in train_bags + eval_bags) + 1, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=candidate.learning_rate, weight_decay=candidate.weight_decay)
    for epoch in range(1, candidate.training_epochs + 1):
        model.train(); order = np.random.default_rng(stable_seed(seed, "epoch", epoch)).permutation(len(train_bags))
        for start in range(0, len(order), batch_size):
            batch = [train_bags[int(index)] for index in order[start:start + batch_size]]
            taxon_ids, counts, mask, reads, labels = collate(batch, transformed, cache_map, candidate.pca_dim, device)
            optimizer.zero_grad(set_to_none=True)
            fused, tax, read, _, _ = model(taxon_ids, counts, mask, reads)
            main_loss = F.cross_entropy(fused, labels)
            auxiliary = 0.5 * (F.cross_entropy(tax, labels) + F.cross_entropy(read, labels))
            loss = main_loss + candidate.auxiliary_loss_weight * auxiliary
            if not torch.isfinite(loss): raise RuntimeError("Non-finite fusion loss")
            loss.backward(); optimizer.step()
    return model, predict(model, eval_bags, transformed, cache_map, candidate, device)


def predict_taxonomy(model, bags, device, return_attention=False):
    model.eval(); probabilities = []; attentions = []
    with torch.inference_mode():
        for start in range(0, len(bags), 32):
            batch = bags[start:start + 32]
            taxon_ids, counts, mask, _ = collate_taxonomy(batch, device)
            logits, weights = model(taxon_ids, counts, mask)
            probabilities.extend(torch.softmax(logits, -1).cpu().numpy())
            if return_attention:
                attentions.extend(
                    weights[index, :len(bag["ids"])].cpu().numpy()
                    for index, bag in enumerate(batch)
                )
    result = np.asarray(probabilities)
    return (result, attentions) if return_attention else result


def train_taxonomy(train_bags, eval_bags, candidate, seed, batch_size, device):
    set_seed(seed)
    n_taxa = max(int(bag["ids"].max()) for bag in train_bags + eval_bags) + 1
    model = TaxonomyOnlyAttentionMIL(n_taxa, candidate).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=candidate.learning_rate, weight_decay=candidate.weight_decay
    )
    for epoch in range(1, candidate.training_epochs + 1):
        model.train()
        order = np.random.default_rng(stable_seed(seed, "epoch", epoch)).permutation(len(train_bags))
        for start in range(0, len(order), batch_size):
            batch = [train_bags[int(index)] for index in order[start:start + batch_size]]
            taxon_ids, counts, mask, labels = collate_taxonomy(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(taxon_ids, counts, mask)
            loss = F.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite taxonomy-only loss")
            loss.backward(); optimizer.step()
    return model, predict_taxonomy(model, eval_bags, device)


def base_identity(args, manifest: dict) -> dict:
    return {"run_manifest_sha256": sha256_file(args.result_root / "run_manifest.json"), "implementation_sha256": manifest["implementation_sha256"]}


def pca_identity(args, manifest, split, fit_rows, transform_rows):
    return {**base_identity(args, manifest), "outer_fold": args.outer_fold, "split": split,
            "fit_sample_ids": [row["biosample_accession"] for row in fit_rows],
            "transform_sample_ids": [row["biosample_accession"] for row in transform_rows],
            "preprocessing": "packed_per_read_l2_then_training_standardscaler_then_pca",
            "pca_dim": PCA_CACHE_DIM, "fit_read_cap": args.pca_fit_read_cap}


def unit_identity(args, manifest, estimator_family, candidate_payload, inner_fold, train_rows, eval_rows, cache_complete):
    batch_size = (
        args.batch_size_samples if estimator_family == "fusion"
        else args.taxonomy_batch_size_samples
    )
    return {**base_identity(args, manifest), "outer_fold": args.outer_fold, "inner_fold": inner_fold,
            "estimator_family": estimator_family, "candidate": candidate_payload,
            "seeds": [int(x) for x in args.seeds.split(",")],
            "batch_size_samples": batch_size,
            "train_sample_ids": [row["biosample_accession"] for row in train_rows],
            "eval_sample_ids": [row["biosample_accession"] for row in eval_rows],
            "pca_cache_complete_sha256": (
                sha256_file(cache_complete) if estimator_family == "fusion" else None
            )}


def prewarm(args, manifest, samples, raw_matrix):
    outer_train, outer_test, inner_splits, _ = resolve_splits(samples, args.outer_fold)
    for inner_fold, (train_rows, _) in enumerate(inner_splits, 1):
        directory = cache_dir(args.pca_cache_dir, args.outer_fold, f"inner_{inner_fold:02d}")
        identity = pca_identity(args, manifest, f"inner_{inner_fold:02d}", train_rows, outer_train)
        write_pca_cache(directory, raw_matrix, train_rows, outer_train, args.pca_fit_read_cap,
                        stable_seed("fusion_pca", args.outer_fold, inner_fold), identity)
    directory = cache_dir(args.pca_cache_dir, args.outer_fold, "outer_refit")
    identity = pca_identity(args, manifest, "outer_refit", outer_train, outer_train + outer_test)
    write_pca_cache(directory, raw_matrix, outer_train, outer_train + outer_test, args.pca_fit_read_cap,
                    stable_seed("fusion_pca", args.outer_fold, "outer_refit"), identity)
    print(f"[READY] outer fold {args.outer_fold} PCA caches")


def estimator_specs(fusion_candidates, taxonomy_candidates):
    specs = []
    for candidate in fusion_candidates:
        payload = candidate_dict(candidate)
        specs.append({
            "estimator_family": "fusion", "candidate_id": candidate.candidate_id,
            "candidate": candidate, "candidate_payload": payload,
            "capacity": candidate.taxon_dim + candidate.read_dim + candidate.fusion_hidden_dim,
            "training_epochs": candidate.training_epochs, "pca_dim": candidate.pca_dim,
        })
    # Formal taxonomy and Evo2 fallback candidates are fitted by the accepted
    # standalone implementations in run_abmil_inner.py, not this joint runner.
    return specs


def unit_dir(args, inner_fold, spec):
    name = f"{spec['estimator_family']}__{spec['candidate_id']}"
    return args.result_root / f"outer_fold_{args.outer_fold:02d}" / "inner_units" / f"fold_{inner_fold:02d}" / name


def inner(args, manifest, samples, specs, device):
    task_count = 5 * len(specs)
    if args.task_index is None or not 1 <= args.task_index <= task_count:
        raise RuntimeError(f"--task-index must be 1..{task_count}")
    inner_fold = (args.task_index - 1) // len(specs) + 1
    spec = specs[(args.task_index - 1) % len(specs)]
    candidate = spec["candidate"]
    outer_train, _, inner_splits, _ = resolve_splits(samples, args.outer_fold)
    train_rows, eval_rows = inner_splits[inner_fold - 1]
    directory = cache_dir(args.pca_cache_dir, args.outer_fold, f"inner_{inner_fold:02d}")
    vocabulary, _ = build_vocabulary(train_rows, candidate.prevalence_min_samples)
    train_bags = make_taxonomy_bags(train_rows, vocabulary); eval_bags = make_taxonomy_bags(eval_rows, vocabulary)
    output = unit_dir(args, inner_fold, spec)
    identity = unit_identity(
        args, manifest, spec["estimator_family"], spec["candidate_payload"], inner_fold,
        train_rows, eval_rows, directory / "COMPLETE.json",
    )
    if (output / "COMPLETE.json").exists(): verify_completion(output, identity); print(f"[SKIP] {output}"); return
    seeds = [int(value) for value in args.seeds.split(",")]; probabilities = []; seed_metrics = []
    labels = np.asarray([ENV_TO_INDEX[str(row["environment"])] for row in eval_rows])
    transformed = cache_map = None
    if spec["estimator_family"] == "fusion":
        transformed, cache_map, _ = load_pca_cache(directory)
    for seed in seeds:
        unit_seed = stable_seed(spec["estimator_family"], "inner", args.outer_fold, inner_fold, seed)
        if spec["estimator_family"] == "fusion":
            _, prediction = train(
                train_bags, eval_bags, transformed, cache_map, candidate, unit_seed,
                args.batch_size_samples, device,
            )
            probability = prediction[0]
        else:
            _, probability = train_taxonomy(
                train_bags, eval_bags, candidate, unit_seed,
                args.taxonomy_batch_size_samples, device,
            )
        probabilities.append(probability); seed_metrics.append(metrics(labels, probability))
    ensemble = np.mean(probabilities, axis=0); scored = metrics(labels, ensemble)
    output.mkdir(parents=True, exist_ok=True)
    rows = [{"sample_id": row["biosample_accession"], "true_label": row["environment"],
             **{f"prob_{env}": ensemble[i, j] for j, env in enumerate(ENVIRONMENTS)}} for i, row in enumerate(eval_rows)]
    write_tsv(output / "predictions.tsv", rows)
    atomic_json(output / "metrics.json", {
        "estimator_family": spec["estimator_family"], "candidate": spec["candidate_payload"],
        "ensemble": scored, "individual_seed_metrics": seed_metrics,
        "vocabulary_size": len(vocabulary),
    })
    write_completion(output, identity, [output / "predictions.tsv", output / "metrics.json"])
    print(json.dumps({
        "outer_fold": args.outer_fold, "inner_fold": inner_fold,
        "estimator_family": spec["estimator_family"], "candidate": candidate.candidate_id,
        **scored,
    }))


def selection_key(row):
    family_rank = {"taxonomy_only": 0, "fusion": 1}[str(row["estimator_family"])]
    return (-float(row["mean_macro_f1"]), float(row["mean_log_loss"]), family_rank,
            int(row["capacity"]), int(row["training_epochs"]), int(row["pca_dim"]),
            str(row["candidate_id"]))


def attention_diagnostics(prefix, weights):
    entropy = float(-(weights * np.log(np.clip(weights, 1e-300, 1))).sum())
    return {
        f"{prefix}_attention_entropy": entropy,
        f"{prefix}_attention_perplexity": float(np.exp(entropy)),
        f"{prefix}_n_eff_inverse_simpson": float(1 / np.square(weights).sum()),
        f"{prefix}_top1_mass": float(np.sort(weights)[-1:].sum()),
        f"{prefix}_top5_mass": float(np.sort(weights)[-5:].sum()),
    }


def refit(args, manifest, samples, specs, device):
    outer_train, outer_test, inner_splits, outer_heldout = resolve_splits(samples, args.outer_fold)
    summaries = []
    for spec in specs:
        fold_metrics = []
        for inner_fold, (train_rows, eval_rows) in enumerate(inner_splits, 1):
            cache_complete = cache_dir(args.pca_cache_dir, args.outer_fold, f"inner_{inner_fold:02d}") / "COMPLETE.json"
            unit = unit_dir(args, inner_fold, spec)
            identity = unit_identity(
                args, manifest, spec["estimator_family"], spec["candidate_payload"],
                inner_fold, train_rows, eval_rows, cache_complete,
            )
            verify_completion(unit, identity)
            fold_metrics.append(json.loads((unit / "metrics.json").read_text())["ensemble"])
        summaries.append({
            "estimator_family": spec["estimator_family"], "candidate_id": spec["candidate_id"],
            "candidate_json": json.dumps(spec["candidate_payload"], sort_keys=True),
            "capacity": spec["capacity"], "training_epochs": spec["training_epochs"],
            "pca_dim": spec["pca_dim"],
            "mean_macro_f1": float(np.mean([x["macro_f1"] for x in fold_metrics])),
            "mean_log_loss": float(np.mean([x["log_loss"] for x in fold_metrics])),
            "mean_macro_auroc": float(np.mean([x["macro_auroc"] for x in fold_metrics])),
        })
    summaries.sort(key=selection_key); selected = summaries[0]
    spec = next(
        item for item in specs
        if item["estimator_family"] == selected["estimator_family"]
        and item["candidate_id"] == selected["candidate_id"]
    )
    candidate = spec["candidate"]
    output = args.result_root / f"outer_fold_{args.outer_fold:02d}"
    inner_hashes = {
        str(path.relative_to(output)): sha256_file(path)
        for path in sorted((output / "inner_units").glob("fold_*/*/COMPLETE.json"))
    }
    identity = {**base_identity(args, manifest), "outer_fold": args.outer_fold,
                "selected_estimator_family": spec["estimator_family"],
                "selected_candidate": spec["candidate_payload"],
                "inner_unit_complete_sha256": inner_hashes}
    if (output / "COMPLETE.json").exists():
        verify_completion(output, identity)
        print(f"[SKIP] verified completed outer fold: {output}")
        return
    write_tsv(output / "candidate_summary.tsv", summaries)
    atomic_json(output / "selected_hyperparameters.json", {
        **selected, "candidate": spec["candidate_payload"], "outer_heldout": outer_heldout,
    })
    vocabulary, names = build_vocabulary(outer_train, candidate.prevalence_min_samples)
    train_bags = make_taxonomy_bags(outer_train, vocabulary); test_bags = make_taxonomy_bags(outer_test, vocabulary)
    all_bags = make_taxonomy_bags(outer_train + outer_test, vocabulary)
    labels = np.asarray([ENV_TO_INDEX[str(row["environment"])] for row in outer_test])
    seeds = [int(value) for value in args.seeds.split(",")]
    predictions = []; tax_attention_seeds = []; models = []
    model_dir = output / "models"; model_dir.mkdir(parents=True, exist_ok=True)
    read_attention_seeds = []; tax_predictions = []; read_predictions = []
    transformed = cache_map = None
    if spec["estimator_family"] == "fusion":
        directory = cache_dir(args.pca_cache_dir, args.outer_fold, "outer_refit")
        transformed, cache_map, _ = load_pca_cache(directory)
    for seed in seeds:
        unit_seed = stable_seed(spec["estimator_family"], "outer", args.outer_fold, seed)
        if spec["estimator_family"] == "fusion":
            model, prediction = train(
                train_bags, test_bags, transformed, cache_map, candidate, unit_seed,
                args.batch_size_samples, device,
            )
            predictions.append(prediction[0]); tax_predictions.append(prediction[1]); read_predictions.append(prediction[2])
            _, _, _, attentions = predict(model, all_bags, transformed, cache_map, candidate, device, True)
            tax_attention_seeds.append(attentions[0]); read_attention_seeds.append(attentions[1])
        else:
            model, probability = train_taxonomy(
                train_bags, test_bags, candidate, unit_seed,
                args.taxonomy_batch_size_samples, device,
            )
            predictions.append(probability)
            _, attention = predict_taxonomy(model, all_bags, device, True)
            tax_attention_seeds.append(attention)
        model_path = model_dir / f"seed_{seed}.pt"
        torch.save({
            "state_dict": model.state_dict(), "estimator_family": spec["estimator_family"],
            "candidate": spec["candidate_payload"], "vocabulary": vocabulary,
            "taxon_names": names, "seed": seed,
        }, model_path); models.append(model_path)
    ensemble = np.mean(predictions, axis=0)
    tax_ensemble = np.mean(tax_predictions, axis=0) if tax_predictions else None
    read_ensemble = np.mean(read_predictions, axis=0) if read_predictions else None
    prediction_rows = []
    for i, row in enumerate(outer_test):
        record = {"outer_fold": args.outer_fold, "sample_id": row["biosample_accession"], "true_label": row["environment"],
                  "selected_estimator_family": spec["estimator_family"],
                  "predicted_label": ENVIRONMENTS[int(ensemble[i].argmax())], "benchmark_project_id": row["benchmark_project_id"]}
        for j, env in enumerate(ENVIRONMENTS):
            record[f"prob_{env}"] = ensemble[i, j]
            record[f"fusion_prob_{env}"] = ensemble[i, j] if spec["estimator_family"] == "fusion" else ""
            record[f"tax_aux_prob_{env}"] = tax_ensemble[i, j] if tax_ensemble is not None else ""
            record[f"read_aux_prob_{env}"] = read_ensemble[i, j] if read_ensemble is not None else ""
            for seed_index, seed in enumerate(seeds):
                record[f"seed_{seed}_prob_{env}"] = predictions[seed_index][i, j]
        prediction_rows.append(record)
    write_tsv(output / "outer_predictions.tsv", prediction_rows)
    outer_metrics = {
        "selected_estimator_family": spec["estimator_family"],
        "selected_ensemble": metrics(labels, ensemble),
        "individual_seed_selected": [
            {"seed": seed, **metrics(labels, probabilities)}
            for seed, probabilities in zip(seeds, predictions, strict=True)
        ],
        "fusion_ensemble": metrics(labels, ensemble) if spec["estimator_family"] == "fusion" else None,
        "taxonomy_auxiliary": metrics(labels, tax_ensemble) if tax_ensemble is not None else None,
        "embedding_auxiliary": metrics(labels, read_ensemble) if read_ensemble is not None else None,
    }
    atomic_json(output / "outer_metrics.json", outer_metrics)
    test_ids = {row["biosample_accession"] for row in outer_test}; tax_rows = []; read_rows = []; diagnostic_rows = []
    for sample_index, bag in enumerate(all_bags):
        row = bag["row"]; tax_weights = np.stack([seed[sample_index] for seed in tax_attention_seeds]); tax_mean = tax_weights.mean(0)
        role = "outer_test" if row["biosample_accession"] in test_ids else "outer_train"
        diagnostics = attention_diagnostics("taxonomy", tax_mean)
        read_mean = None
        if read_attention_seeds:
            read_weights = np.stack([seed[sample_index] for seed in read_attention_seeds]); read_mean = read_weights.mean(0)
            diagnostics.update(attention_diagnostics("embedding", read_mean))
        diagnostic_rows.append({"outer_fold": args.outer_fold, "sample_id": row["biosample_accession"], "environment": row["environment"],
                                "split_role": role, "estimator_family": spec["estimator_family"], **diagnostics})
        for rank, index in enumerate(np.argsort(-tax_mean)[:args.top_k_attention], 1):
            token = bag["tokens"][int(index)]
            abundance = float(bag["counts"][int(index)] / np.sum(bag["counts"]))
            tax_rows.append({"outer_fold": args.outer_fold, "sample_id": row["biosample_accession"], "environment": row["environment"],
                             "split_role": role, "attention_rank": rank, "token": token,
                             "taxon_name": names.get(token, token), "read_count": int(bag["counts"][int(index)]),
                             "retained_genus_reads": int(np.sum(bag["counts"])),
                             "relative_abundance": abundance, "attention_mean": float(tax_mean[index]),
                             "attention_sd": float(tax_weights[:, index].std(ddof=1)),
                             "attention_enrichment": float(tax_mean[index] / abundance)})
        if read_mean is not None:
            for rank, index in enumerate(np.argsort(-read_mean)[:args.top_k_attention], 1):
                read_rows.append({"outer_fold": args.outer_fold, "sample_id": row["biosample_accession"], "environment": row["environment"],
                                  "split_role": role, "attention_rank": rank, "packed_read_offset": int(index),
                                  "attention_mean": float(read_mean[index]), "attention_sd": float(read_weights[:, index].std(ddof=1))})
    write_tsv(output / "attention_diagnostics.tsv", diagnostic_rows); write_tsv(output / "high_attention_taxa.tsv", tax_rows)
    artifacts = [output / name for name in ("candidate_summary.tsv", "selected_hyperparameters.json", "outer_predictions.tsv", "outer_metrics.json",
                 "attention_diagnostics.tsv", "high_attention_taxa.tsv")] + models
    if read_rows:
        write_tsv(output / "high_attention_embedding_reads.tsv", read_rows)
        artifacts.append(output / "high_attention_embedding_reads.tsv")
    write_completion(output, identity, artifacts)
    print(json.dumps({"outer_fold": args.outer_fold, "selected": candidate.candidate_id,
                      "estimator_family": spec["estimator_family"], **outer_metrics["selected_ensemble"]}))


def main() -> None:
    args = parse_args(); manifest = json.loads((args.result_root / "run_manifest.json").read_text())
    for name, expected in manifest["implementation_sha256"].items():
        path = Path(__file__).resolve().parent / name
        if path.is_file() and sha256_file(path) != expected: raise RuntimeError(f"Implementation changed after prepare: {path}")
    expected_runtime = {
        "pca_fit_read_cap": args.pca_fit_read_cap,
        "batch_size_samples": args.batch_size_samples,
        "taxonomy_batch_size_samples": args.taxonomy_batch_size_samples,
        "seeds": [int(value) for value in args.seeds.split(",")],
    }
    observed_runtime = {key: manifest[key] for key in expected_runtime}
    if observed_runtime != expected_runtime:
        raise RuntimeError(
            f"Runtime protocol differs from immutable run manifest: "
            f"expected={observed_runtime} observed={expected_runtime}"
        )
    panel_hashes = {
        "candidate_panel": sha256_file(args.candidate_panel),
        "taxonomy_candidate_panel": sha256_file(args.taxonomy_candidate_panel),
    }
    for key, observed in panel_hashes.items():
        if manifest[key]["sha256"] != observed:
            raise RuntimeError(f"Candidate panel changed after prepare: {args.candidate_panel if key == 'candidate_panel' else args.taxonomy_candidate_panel}")
    packed_path = args.packed_dir / "embeddings.npy"
    packed_stat = packed_path.stat(); packed_identity = manifest["packed_artifacts"]["embeddings.npy"]
    if packed_stat.st_size != int(packed_identity["size_bytes"]):
        raise RuntimeError(f"Packed embedding changed after full prepare verification: {packed_path}")
    packed_samples = args.packed_dir / "samples.tsv"; samples_stat = packed_samples.stat()
    samples_identity = manifest["packed_artifacts"]["samples.tsv"]
    if samples_stat.st_size != int(samples_identity["size_bytes"]):
        raise RuntimeError(f"Packed sample index changed after full prepare verification: {packed_samples}")
    samples, raw_matrix = load_samples(args.metadata, args.reports_dir, args.packed_dir)
    split_identity = manifest.get("split_manifest")
    if not isinstance(split_identity, dict) or split_identity.get("sha256") != sha256_file(args.split_manifest):
        raise RuntimeError("Canonical split manifest identity mismatch")
    verify_canonical_split_manifest(samples, args.split_manifest)
    fusion_candidates = load_candidates(args.candidate_panel)
    taxonomy_candidates = load_taxonomy_candidates(args.taxonomy_candidate_panel)
    specs = estimator_specs(fusion_candidates, taxonomy_candidates)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    if args.phase in {"inner", "refit"} and device.type != "cuda": raise RuntimeError("Training phases require CUDA")
    if args.phase == "prewarm": prewarm(args, manifest, samples, raw_matrix)
    elif args.phase == "inner": inner(args, manifest, samples, specs, device)
    else: refit(args, manifest, samples, specs, device)


if __name__ == "__main__": main()

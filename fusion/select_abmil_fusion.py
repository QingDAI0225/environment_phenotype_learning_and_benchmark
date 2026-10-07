#!/usr/bin/env python3
"""Select ABMIL joint or either accepted standalone, and probability blend."""
from __future__ import annotations

import os

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, log_loss

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / 'fusion/abmil_joint'))
from common import (ENVIRONMENTS, build_vocabulary, load_candidates, load_pca_cache,
                    load_samples, make_taxonomy_bags, resolve_splits, stable_seed)  # noqa: E402
from run import train  # noqa: E402

ROOT = Path(os.environ["PROJECT_ROOT"])
DATA = ROOT / 'embedding_results/method_benchmark_data_20260503'
TAX = DATA / 'analyses/taxonomy_training_matched_fullpluspfp_v1'
GENUS = DATA / 'analyses/taxonomy_pinned_kraken_reproduction_v1/abmil/genus'
EMB = DATA / 'analyses/abmil_reconstructed_index_parity_v1/units/depth_2000'
RESULT = DATA / 'analyses/final_fusion_2000_v1/genus/abmil'
PACKED = DATA / 'feature_cache/anchor_allocation_shift0_l20_4kb_l2_seed20260819_schema2'
PCA = DATA / 'analyses/taxonomy_embedding_attention_mil_joint_residual_canonical_v3/pca_cache'
META = PACKAGE / 'metadata/core_samples.tsv'
WEIGHTS = (0.25, 0.5, 0.75)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def write_tsv(path: Path, values: list[dict]) -> None:
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(values)


def probabilities(path: Path, expected: list[str], labels: dict[str, str],
                  prefix: str = 'prob_', replicate: bool = False) -> np.ndarray:
    data = tsv(path)
    if replicate:
        data = [row for row in data if int(row['replicate']) == 1]
    found = {row['sample_id']: row for row in data}
    if set(found) != set(expected) or len(found) != len(expected):
        raise RuntimeError(f'Prediction panel mismatch: {path}')
    if any(found[s]['true_label'] != labels[s] for s in expected):
        raise RuntimeError(f'Prediction labels differ from canonical panel: {path}')
    p = np.asarray([[float(found[s][f'{prefix}{env}']) for env in ENVIRONMENTS] for s in expected])
    if np.any(~np.isfinite(p)) or np.any(p < 0) or not np.allclose(p.sum(1), 1, atol=1e-4):
        raise RuntimeError(f'Invalid probability matrix: {path}')
    return p


def metric(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {'macro_f1': float(f1_score(y, p.argmax(1), labels=np.arange(5), average='macro', zero_division=0)),
            'accuracy': float(accuracy_score(y, p.argmax(1))),
            'log_loss': float(log_loss(y, p / p.sum(1, keepdims=True), labels=np.arange(5)))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--outer-fold', type=int, choices=range(1, 7), required=True)
    parser.add_argument('--selection-only', action='store_true')
    args = parser.parse_args()
    fold = args.outer_fold
    audit_path = RESULT / 'PCA_REUSE_AUDIT.json'
    if not audit_path.is_file() or json.loads(audit_path.read_text())['n_caches'] != 36:
        raise RuntimeError('ABMIL PCA cache audit has not passed')
    samples, _ = load_samples(META, TAX / 'reports_2000', PACKED)
    labels = {row['biosample_accession']: row['environment'] for row in samples}
    outer_train, outer_test, inner, _ = resolve_splits(samples, fold)
    test_ids = [row['biosample_accession'] for row in outer_test]
    tax_source = GENUS / f'outer_fold_{fold:02d}'
    emb_source = EMB / f'outer_fold_{fold:02d}'
    for source in (tax_source, emb_source):
        if not (source / 'COMPLETE.json').is_file():
            raise RuntimeError(f'Missing accepted standalone: {source}')
    joint_root = RESULT / 'joint'
    candidates = load_candidates(PACKAGE / 'fusion/abmil_joint/candidate_panel.tsv')
    inner_source = {}
    scores = []
    for mode in ('taxonomy', 'embedding'):
        fold_scores = []
        for number, (_, eval_rows) in enumerate(inner, 1):
            unit = RESULT / f'standalone_inner/outer_fold_{fold:02d}/inner_{number:02d}'
            if not (unit / 'COMPLETE.json').is_file():
                raise RuntimeError(f'Missing accepted standalone inner refit: {unit}')
            expected = [row['biosample_accession'] for row in eval_rows]
            y = np.asarray([ENVIRONMENTS.index(row['environment']) for row in eval_rows])
            p = probabilities(unit / 'predictions.tsv', expected, labels,
                              'tax_prob_' if mode == 'taxonomy' else 'emb_prob_')
            inner_source[(mode, number)] = p
            fold_scores.append(metric(y, p))
        scores.append({'strategy': mode,
                       'mean_macro_f1': float(np.mean([item['macro_f1'] for item in fold_scores])),
                       'mean_log_loss': float(np.mean([item['log_loss'] for item in fold_scores]))})
    for candidate in candidates:
        fold_scores = []
        for number, (_, eval_rows) in enumerate(inner, 1):
            unit = joint_root / f'outer_fold_{fold:02d}/inner_units/fold_{number:02d}/fusion__{candidate.candidate_id}'
            if not (unit / 'COMPLETE.json').is_file():
                raise RuntimeError(f'Missing joint inner candidate: {unit}')
            expected = [row['biosample_accession'] for row in eval_rows]
            y = np.asarray([ENVIRONMENTS.index(row['environment']) for row in eval_rows])
            p = probabilities(unit / 'predictions.tsv', expected, labels)
            fold_scores.append(metric(y, p))
        scores.append({'strategy': f'joint:{candidate.candidate_id}',
                       'mean_macro_f1': float(np.mean([item['macro_f1'] for item in fold_scores])),
                       'mean_log_loss': float(np.mean([item['log_loss'] for item in fold_scores]))})
    for weight in WEIGHTS:
        fold_scores = []
        for number, (_, eval_rows) in enumerate(inner, 1):
            y = np.asarray([ENVIRONMENTS.index(row['environment']) for row in eval_rows])
            p = (1 - weight) * inner_source[('taxonomy', number)] + weight * inner_source[('embedding', number)]
            fold_scores.append(metric(y, p))
        scores.append({'strategy': f'blend:{weight:g}',
                       'mean_macro_f1': float(np.mean([item['macro_f1'] for item in fold_scores])),
                       'mean_log_loss': float(np.mean([item['log_loss'] for item in fold_scores]))})
    policy_sets = {'feature': {'taxonomy', 'embedding'} | {f'joint:{x.candidate_id}' for x in candidates},
                   'probability': {'taxonomy', 'embedding'} | {f'blend:{x:g}' for x in WEIGHTS}}
    selected = {}
    for policy, allowed in policy_sets.items():
        pool = [row for row in scores if row['strategy'] in allowed]
        selected[policy] = dict(min(pool, key=lambda row: (-row['mean_macro_f1'], row['mean_log_loss'],
                                                     pool.index(row))))
    if args.selection_only:
        print(json.dumps({'fold': fold, 'selection': selected}))
        return
    output = RESULT / f'outer_fold_{fold:02d}'
    source_paths = ([tax_source / 'COMPLETE.json', emb_source / 'COMPLETE.json',
                     audit_path, PACKED / 'COMPLETE.json', Path(__file__)] +
                    sorted((joint_root / f'outer_fold_{fold:02d}/inner_units').glob('fold_*/*/COMPLETE.json')) +
                    sorted((RESULT / f'standalone_inner/outer_fold_{fold:02d}').glob('inner_*/COMPLETE.json')))
    identity = {'schema': 1, 'fold': fold, 'depth': 2000, 'selected': selected,
                'source_sha256': {str(path): sha(path) for path in source_paths},
                'policy': {'feature': 'joint_56_candidates_or_either_formal_standalone',
                           'probability': 'either_formal_standalone_or_25_50_75_percent_blend'}}
    complete = output / 'COMPLETE.json'
    if complete.is_file():
        old = json.loads(complete.read_text())
        if old['identity'] != identity or any(sha(output / name) != digest for name, digest in old['artifacts'].items()):
            raise RuntimeError(f'Completed ABMIL fusion changed: {complete}')
        print(f'[SKIP] {output}')
        return
    tax_outer = probabilities(tax_source / 'outer_ensemble_predictions.tsv', test_ids, labels)
    emb_outer = probabilities(emb_source / 'ensemble_predictions.tsv', test_ids, labels, replicate=True)
    predictions = []
    output.mkdir(parents=True, exist_ok=True)
    for policy, choice in selected.items():
        strategy = choice['strategy']
        if strategy == 'taxonomy':
            p = tax_outer
        elif strategy == 'embedding':
            p = emb_outer
        elif strategy.startswith('blend:'):
            weight = float(strategy.split(':', 1)[1])
            p = (1 - weight) * tax_outer + weight * emb_outer
        else:
            if not torch.cuda.is_available():
                raise RuntimeError('Selected ABMIL joint refit requires CUDA')
            candidate_id = strategy.split(':', 1)[1]
            candidate = next(item for item in candidates if item.candidate_id == candidate_id)
            vocab, _ = build_vocabulary(outer_train, candidate.prevalence_min_samples)
            train_bags = make_taxonomy_bags(outer_train, vocab)
            test_bags = make_taxonomy_bags(outer_test, vocab)
            transformed, cache_map, _ = load_pca_cache(PCA / f'outer_fold_{fold:02d}/outer_refit')
            seed_probs = []
            for seed in (1729, 271828, 314159):
                model, prediction = train(train_bags, test_bags, transformed, cache_map, candidate,
                                          stable_seed('fusion', 'outer', fold, seed), 4, torch.device('cuda'))
                seed_probs.append(prediction[0])
                torch.save({'state_dict': model.state_dict(), 'candidate_id': candidate_id,
                            'vocabulary': vocab, 'seed': seed}, output / f'joint_seed_{seed}.pt')
            p = np.mean(seed_probs, axis=0)
        y = np.asarray([ENVIRONMENTS.index(row['environment']) for row in outer_test])
        for i, row in enumerate(outer_test):
            predictions.append({'outer_fold': fold, 'policy': policy, 'selected_strategy': strategy,
                                'sample_id': row['biosample_accession'], 'true_label': row['environment'],
                                'predicted_label': ENVIRONMENTS[int(p[i].argmax())],
                                **{f'prob_{env}': float(p[i, j]) for j, env in enumerate(ENVIRONMENTS)}})
        selected[policy]['outer_metrics'] = metric(y, p)
    write_tsv(output / 'outer_predictions.tsv', predictions)
    write_tsv(output / 'inner_strategy_scores.tsv', scores)
    (output / 'selection.json').write_text(json.dumps(selected, indent=2, sort_keys=True) + '\n')
    identity['selected'] = {key: {field: value for field, value in row.items() if field != 'outer_metrics'}
                            for key, row in selected.items()}
    artifacts = {path.name: sha(path) for path in output.iterdir() if path.is_file() and path.name != 'COMPLETE.json'}
    complete.write_text(json.dumps({'identity': identity, 'artifacts': artifacts}, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'fold': fold, 'selected': {key: row['strategy'] for key, row in selected.items()}}))


if __name__ == '__main__':
    main()

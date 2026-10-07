#!/usr/bin/env python3
"""Nested, two-sided fallback fusion of the accepted 2000-read XGB models.

The outer fallback probabilities are copied from the accepted standalone runs.
Only the joint feature model is newly fitted on the outer training projects.
"""
from __future__ import annotations

import os

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss

PACKAGE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PACKAGE / "taxonomy" / "matched_depth_retrain"),
                str(PACKAGE / "taxonomy" / "taxonomy"),
                str(PACKAGE / "taxonomy" / "environment_attention_optuna"),
                str(PACKAGE / "taxonomy" / "shared")]
from common import kraken_counts, panel  # noqa: E402
from splits import split_sample_ids  # noqa: E402
from run_xgb_nested_cv import (ENV_ORDER, build_relative_abundance_matrix,
                               fit_xgb, reference_trials, sample_random_trial)  # noqa: E402

ROOT = Path(os.environ["PROJECT_ROOT"])
DATA = ROOT / 'embedding_results/method_benchmark_data_20260503/analyses'
TAX = DATA / 'taxonomy_training_matched_fullpluspfp_v1'
KMEANS = DATA / 'kmeans_xgb_reproduction_v1'
OUTPUT = DATA / 'final_fusion_2000_v1/genus/xgb'
RANK = 'genus'
WEIGHTS = (0.25, 0.5, 0.75)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def write_rows(path: Path, values: list[dict]) -> None:
    if not values:
        raise ValueError(path)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(values)


def score(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.asarray(p, dtype=np.float64)
    return {'macro_f1': float(f1_score(y, p.argmax(1), labels=np.arange(5), average='macro', zero_division=0)),
            'accuracy': float(accuracy_score(y, p.argmax(1))),
            'log_loss': float(log_loss(y, p, labels=np.arange(5)))}


def probabilities(path: Path, expected: list[str], labels: dict[str, str], id_col: str,
                  replicate: bool = False, depth: int | None = None) -> np.ndarray:
    data = rows(path)
    if replicate:
        data = [row for row in data if int(row['replicate']) == 1]
    if depth is not None:
        data = [row for row in data if int(row['depth']) == depth]
    mapped = {row[id_col]: row for row in data}
    if len(mapped) != len(expected) or set(mapped) != set(expected):
        raise RuntimeError(f'Prediction panel mismatch: {path}')
    result = []
    for sample in expected:
        row = mapped[sample]
        if row['true_label'] != labels[sample]:
            raise RuntimeError(f'Prediction label mismatch: {path} {sample}')
        p = np.asarray([float(row[f'prob_{env}']) for env in ENV_ORDER])
        if not np.all(np.isfinite(p)) or not np.isclose(p.sum(), 1, atol=1e-5):
            raise RuntimeError(f'Invalid probabilities: {path} {sample}')
        result.append(p)
    return np.stack(result)


def refresh_outer_fallbacks(output: Path, tax_outer: np.ndarray, km_outer: np.ndarray,
                            test_ids: list[str], tax_complete: Path) -> None:
    """Replay frozen inner selections using the archived standalone outer model."""
    marker = output / 'COMPLETE.json'
    old = json.loads(marker.read_text())
    for name, expected in old['artifacts'].items():
        if digest(output / name) != expected:
            raise RuntimeError(f'Changed existing fusion artifact: {output / name}')
    selections = json.loads((output / 'selection.json').read_text())
    existing = rows(output / 'outer_predictions.tsv')
    if len(existing) != 50:
        raise RuntimeError('Expected 25 outer samples for each fusion policy')
    index = {sample: i for i, sample in enumerate(test_ids)}
    for row in existing:
        strategy = selections[row['policy']]['strategy']
        if row['selected_strategy'] != strategy:
            raise RuntimeError('Frozen strategy and outer prediction disagree')
        i = index[row['sample_id']]
        if strategy == 'taxonomy':
            p = tax_outer[i]
        elif strategy == 'embedding':
            p = km_outer[i]
        elif strategy.startswith('blend_'):
            weight = float(strategy.removeprefix('blend_'))
            p = (1 - weight) * tax_outer[i] + weight * km_outer[i]
        elif strategy == 'joint':
            continue
        else:
            raise RuntimeError(f'Unknown frozen fusion strategy: {strategy}')
        row['predicted_label'] = ENV_ORDER[int(p.argmax())]
        for j, label in enumerate(ENV_ORDER):
            row[f'prob_{label}'] = float(p[j])
    write_rows(output / 'outer_predictions.tsv', existing)
    identity = old['identity']
    identity['source'][str(tax_complete)] = digest(tax_complete)
    identity['implementation'][str(Path(__file__))] = digest(Path(__file__))
    artifacts = {path.name: digest(path) for path in output.iterdir()
                 if path.is_file() and path.name != 'COMPLETE.json'}
    marker.write_text(json.dumps({'identity': identity, 'artifacts': artifacts,
                                  'outer_fallback_replay': 'frozen inner selections; corrected saved taxonomy XGBoost model'},
                                 sort_keys=True, indent=2) + '\n')
    print(json.dumps({'fold': int(output.name.removeprefix('outer_fold_')),
                      'refreshed_fallbacks': {key: value['strategy'] for key, value in selections.items()}}))


def kmeans_cache(summary: dict[str, str], fold: int, expected: set[str]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[Path]]:
    candidate = Path(summary['candidate_dir'])
    if not candidate.is_relative_to(KMEANS / 'feature_cache'):
        raise RuntimeError(f'K-means cache outside accepted frozen root: {candidate}')
    suffix = ('centroid_features.tsv' if summary['candidate_family'] == 'centroiddiag'
              else 'cluster_abundance.tsv')
    folder = candidate / f'fold_{fold}'
    files = [folder / f'train_biosample_{suffix}', folder / f'test_biosample_{suffix}']
    train_rows, test_rows = [rows(path) for path in files]
    columns = [key for key in train_rows[0] if key.startswith(('abundance_', 'mean_dist_', 'sd_dist_', 'high_dist_frac_'))]
    if summary['candidate_family'] == 'abundance':
        columns = [key for key in train_rows[0] if key.startswith('cluster_')]
    if len(columns) != int(summary['feature_dim']):
        raise RuntimeError('Unexpected accepted K-means feature dimension')
    def convert(table: list[dict[str, str]]) -> dict[str, np.ndarray]:
        return {row['biosample_accession']: np.asarray([float(row[col]) for col in columns], dtype=np.float64)
                for row in table}
    train, test = convert(train_rows), convert(test_rows)
    if set(train) | set(test) != expected or set(train) & set(test):
        raise RuntimeError('Accepted K-means cache sample mismatch')
    return train, test, files


def kmeans_trial(summary: dict[str, str]) -> dict[str, object]:
    value: dict[str, object] = {'seed': 20260629 if summary['selected_trial_id'] == 'trial00' else
                                20260630 if summary['selected_trial_id'] == 'trial01' else
                                20260629 + 100 + int(summary['selected_trial_id'][5:]) - 2}
    for name in ('n_estimators', 'max_depth'):
        value[name] = int(summary[name])
    for name in ('learning_rate', 'subsample', 'colsample_bytree', 'min_child_weight',
                 'reg_lambda', 'reg_alpha', 'gamma'):
        value[name] = float(summary[name])
    return value


def scaled(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train.mean(0, keepdims=True)
    std = train.std(0, keepdims=True)
    std[std < 1e-8] = 1.0
    return (train - mean) / std, (test - mean) / std


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--outer-fold', type=int, choices=range(1, 7), required=True)
    parser.add_argument('--xgb-jobs', type=int, default=4)
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--refresh-outer-fallbacks', action='store_true')
    args = parser.parse_args()
    fold = args.outer_fold
    tax_path = TAX / f'results/xgb/{RANK}/depth_2000/train_rep_01/outer_fold_{fold:02d}'
    km_path = KMEANS / f'results/outer_fold_{fold:02d}'
    for path in (tax_path / 'COMPLETE.json', tax_path / 'selected_candidate.json',
                 tax_path / 'outer_predictions.tsv',
                 km_path / f'fold_{fold}_selected_summary.tsv',
                 km_path / 'predictions.tsv', Path(__file__)):
        if not path.is_file():
            raise RuntimeError(f'Missing accepted input: {path}')
    source, core, split_rows, outer_train, outer_test = panel(
        TAX / 'source_compat', None, TAX / 'reports_2000/sampled_read_id_manifest.tsv', 2000, fold)
    labels = {sample: core[sample]['environment'] for sample in core}
    label_idx = {sample: ENV_ORDER.index(env) for sample, env in labels.items()}
    order = {sample: i for i, sample in enumerate(core)}
    train_ids = sorted(outer_train, key=order.__getitem__)
    test_ids = sorted(outer_test, key=order.__getitem__)
    km_summary = rows(km_path / f'fold_{fold}_selected_summary.tsv')[0]
    matches = [row for row in rows(km_path / 'candidate_best_trials.tsv')
               if row['candidate_family'] == km_summary['candidate_family']
               and row['k'] == km_summary['k']
               and row['trial_id'] == km_summary['selected_trial_id']]
    if len(matches) != 1:
        raise RuntimeError('Accepted K-means selected candidate is ambiguous')
    km_summary['candidate_dir'] = matches[0]['candidate_dir']
    km_train, km_test, km_files = kmeans_cache(km_summary, fold, set(core))
    km_outer = probabilities(km_path / 'predictions.tsv', test_ids, labels, 'biosample_accession')
    tax_outer = probabilities(tax_path / 'outer_predictions.tsv', test_ids, labels,
                              'sample_id', True, 2000)
    count_raw, report_hashes = kraken_counts(TAX / 'reports_2000', 2000, set(core), RANK, range(1, 2))
    counts = {sample: count_raw[(1, sample)] for sample in core}
    tax_config = json.loads((tax_path / 'selected_candidate.json').read_text())['config']
    km_config = kmeans_trial(km_summary)
    if args.validate_only:
        print(json.dumps({'fold': fold, 'n_train': len(train_ids), 'n_test': len(test_ids),
                          'kmeans_family': km_summary['candidate_family'],
                          'kmeans_k': km_summary['k'], 'n_taxonomy_reports': len(report_hashes)}))
        return
    output = OUTPUT / f'outer_fold_{fold:02d}'
    if args.refresh_outer_fallbacks:
        refresh_outer_fallbacks(output, tax_outer, km_outer, test_ids,
                                tax_path / 'COMPLETE.json')
        return
    identity = {'schema': 1, 'fold': fold, 'depth': 2000, 'rank': RANK,
                'source': {str(path): digest(path) for path in
                           (tax_path / 'COMPLETE.json',
                            km_path / f'fold_{fold}_selected_summary.tsv',
                            km_path / 'candidate_best_trials.tsv',
                            km_path / 'predictions.tsv', *km_files,
                            TAX / 'reports_2000/sampled_read_id_manifest.tsv',
                            Path(source['split_manifest']))},
                'report_sha256': report_hashes,
                'implementation': {str(path): digest(path) for path in
                                   (Path(__file__), PACKAGE / 'taxonomy/taxonomy/run_xgb_nested_cv.py',
                                    PACKAGE / 'kmeans_xgb/kmeans/run_nested_cv.py')},
                'joint_trials': 'taxonomy_genus_2_reference_plus_64_random_seed_20260601',
                'late_weights': WEIGHTS,
                'kmeans_feature_protocol': 'accepted_outer_train_codebook_and_inner_project_CV'}
    output = OUTPUT / f'outer_fold_{fold:02d}'
    complete = output / 'COMPLETE.json'
    if complete.is_file():
        old = json.loads(complete.read_text())
        if old['identity'] != identity or any(digest(output / name) != sha for name, sha in old['artifacts'].items()):
            raise RuntimeError(f'Completed fusion identity changed: {complete}')
        print(f'[SKIP] {output}')
        return
    inner = []
    for inner_fold in range(1, 6):
        ids_train = sorted(split_sample_ids(split_rows, fold, inner_fold, 'inner_train'), key=order.__getitem__)
        ids_val = sorted(split_sample_ids(split_rows, fold, inner_fold, 'inner_validation'), key=order.__getitem__)
        if len(ids_train) != 100 or len(ids_val) != 25 or set(ids_train) | set(ids_val) != outer_train:
            raise RuntimeError('Invalid project-disjoint inner split')
        if {core[s]['source_bioproject_accession'] for s in ids_train} & {core[s]['source_bioproject_accession'] for s in ids_val}:
            raise RuntimeError('BioProject leakage in inner CV')
        taxa = sorted({name for s in ids_train for name in counts[s]})
        tax_a, tax_b = [build_relative_abundance_matrix(
            [{'biosample_accession': s} for s in ids], counts, taxa) for ids in (ids_train, ids_val)]
        km_a, km_b = scaled(np.stack([km_train[s] for s in ids_train]), np.stack([km_train[s] for s in ids_val]))
        y_a = np.asarray([label_idx[s] for s in ids_train])
        y_b = np.asarray([label_idx[s] for s in ids_val])
        tax_model = fit_xgb(tax_a, y_a, tax_config, 20260601 + fold * 100 + inner_fold, args.xgb_jobs)
        km_model = fit_xgb(km_a, y_a, km_config, int(km_config['seed']) + fold * 100 + inner_fold, args.xgb_jobs)
        inner.append({'train': np.concatenate((tax_a, km_a), axis=1),
                      'val': np.concatenate((tax_b, km_b), axis=1), 'y_train': y_a, 'y_val': y_b,
                      'taxonomy': np.asarray(tax_model.predict_proba(tax_b)),
                      'embedding': np.asarray(km_model.predict_proba(km_b))})
    trials = reference_trials(RANK)
    rng = np.random.default_rng(20260601)
    trials += [sample_random_trial(rng, i) for i in range(1, 65)]
    joint_scores = []
    for trial in trials:
        evaluations = []
        for index, data in enumerate(inner, 1):
            model = fit_xgb(data['train'], data['y_train'], trial, 20260601 + fold * 100 + index, args.xgb_jobs)
            evaluations.append(score(data['y_val'], model.predict_proba(data['val'])))
        joint_scores.append({'strategy': 'joint', 'trial': trial,
                             'mean_macro_f1': float(np.mean([x['macro_f1'] for x in evaluations])),
                             'mean_log_loss': float(np.mean([x['log_loss'] for x in evaluations]))})
    best_joint = min(joint_scores, key=lambda x: (-round(x['mean_macro_f1'], 6),
                                                  round(x['mean_log_loss'], 8),
                                                  next(i for i, trial in enumerate(trials) if trial['tag'] == x['trial']['tag'])))
    def mean_score(name: str, weight: float | None = None) -> dict:
        evaluations = []
        for data in inner:
            p = (data[name] if weight is None else
                 (1 - weight) * data['taxonomy'] + weight * data['embedding'])
            evaluations.append(score(data['y_val'], p))
        return {'strategy': name if weight is None else f'blend_{weight:g}',
                'mean_macro_f1': float(np.mean([x['macro_f1'] for x in evaluations])),
                'mean_log_loss': float(np.mean([x['log_loss'] for x in evaluations]))}
    singles = [mean_score('taxonomy'), mean_score('embedding')]
    blends = [mean_score('blend', weight) for weight in WEIGHTS]
    policies = {'feature': singles + [best_joint], 'probability': singles + blends}
    selections = {name: min(candidate, key=lambda x: (-round(x['mean_macro_f1'], 6),
                                                     round(x['mean_log_loss'], 8),
                                                     candidate.index(x)))
                  for name, candidate in policies.items()}
    output.mkdir(parents=True, exist_ok=True)
    predictions = []
    for policy, choice in selections.items():
        strategy = choice['strategy']
        if strategy == 'taxonomy':
            p = tax_outer
        elif strategy == 'embedding':
            p = km_outer
        elif strategy.startswith('blend_'):
            weight = float(strategy.removeprefix('blend_'))
            p = (1 - weight) * tax_outer + weight * km_outer
        else:
            taxa = sorted({name for s in train_ids for name in counts[s]})
            tax_a, tax_b = [build_relative_abundance_matrix(
                [{'biosample_accession': s} for s in ids], counts, taxa) for ids in (train_ids, test_ids)]
            km_a, km_b = scaled(np.stack([km_train[s] for s in train_ids]),
                                np.stack([km_test[s] for s in test_ids]))
            train_x, test_x = np.concatenate((tax_a, km_a), axis=1), np.concatenate((tax_b, km_b), axis=1)
            model = fit_xgb(train_x, np.asarray([label_idx[s] for s in train_ids]),
                            choice['trial'], 20260601 + fold, args.xgb_jobs)
            p = np.asarray(model.predict_proba(test_x))
            model.save_model(output / 'joint_xgb.json')
        for i, sample in enumerate(test_ids):
            predictions.append({'fold': fold, 'policy': policy, 'selected_strategy': strategy,
                                'sample_id': sample, 'true_label': labels[sample],
                                'predicted_label': ENV_ORDER[int(p[i].argmax())],
                                **{f'prob_{env}': float(p[i, j]) for j, env in enumerate(ENV_ORDER)}})
    write_rows(output / 'outer_predictions.tsv', predictions)
    (output / 'selection.json').write_text(json.dumps(selections, sort_keys=True, indent=2) + '\n')
    (output / 'joint_trial_scores.json').write_text(json.dumps(joint_scores, sort_keys=True, indent=2) + '\n')
    artifacts = {path.name: digest(path) for path in output.iterdir() if path.name != 'COMPLETE.json' and path.is_file()}
    complete.write_text(json.dumps({'identity': identity, 'artifacts': artifacts}, sort_keys=True, indent=2) + '\n')
    print(json.dumps({'fold': fold, 'selected': {k: v['strategy'] for k, v in selections.items()}}))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Audit and summarize paired 10-training-model mean/TNF depth ablations."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

import run_matched as source
from run_ablation_matched import selection_unit

ENV = source.ENV_ORDER


def rows(path: Path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=('mean_pooling', 'tnf_abmil'), required=True)
    parser.add_argument('--units-root', type=Path, required=True)
    parser.add_argument('--full-depth-root', type=Path, help='Full-depth units written by run.py')
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    scores = []
    hashes = {}
    panel_reference = None
    for depth in source.DEPTHS:
        for train_rep in ((1,) if depth == 2000 else range(1, 11)):
            by_rep = defaultdict(dict)
            for fold in range(1, 7):
                unit = (args.units_root / args.method / f'depth_{depth:04d}' /
                        f'train_rep_{train_rep:02d}' / f'outer_fold_{fold:02d}')
                selected_source = selection_unit(args.source_root, args.full_depth_root, depth, train_rep, fold)
                complete = json.loads((unit / 'COMPLETE.json').read_text())
                manifest_path = unit / 'run_manifest.json'
                if complete['run_manifest_sha256'] != source.sha256_file(manifest_path):
                    raise RuntimeError(f'Changed ablation manifest: {unit}')
                manifest = json.loads(manifest_path.read_text())
                if (manifest['method'] != args.method or manifest['depth'] != depth or
                        manifest['training_replicate'] != train_rep or
                        manifest['outer_fold'] != fold or not manifest['align_main'] or
                        manifest['test_replicates'] != list(range(1, 11))):
                    raise RuntimeError(f'Wrong unit protocol: {unit}')
                selected_path = selected_source / 'selected_candidate.json'
                if manifest['source'][str(selected_path.resolve())] != source.sha256_file(selected_path):
                    raise RuntimeError(f'Ablation no longer paired to source: {unit}')
                for name, digest in complete['artifacts'].items():
                    if source.sha256_file(unit / name) != digest:
                        raise RuntimeError(f'Changed artifact: {unit / name}')
                prediction_path = unit / 'ensemble_predictions.tsv'
                hashes[str(prediction_path)] = complete['artifacts'][prediction_path.name]
                local = rows(prediction_path)
                if len(local) != 250:
                    raise RuntimeError(f'Expected 25 samples x 10 test replicates: {unit}')
                for row in local:
                    rep = int(row['replicate'])
                    if (not 1 <= rep <= 10 or int(row['outer_fold']) != fold or
                            int(row['depth']) != depth or row['sample_id'] in by_rep[rep]):
                        raise RuntimeError(f'Invalid prediction row: {unit}')
                    by_rep[rep][row['sample_id']] = row
            for test_rep in ((1,) if depth == 2000 else range(1, 11)):
                by_sample = by_rep[test_rep]
                if len(by_sample) != 150:
                    raise RuntimeError(f'Incomplete OOF: {depth}/{train_rep}/{test_rep}')
                panel = {s: (r['true_label'], int(r['outer_fold'])) for s, r in by_sample.items()}
                if panel_reference is None:
                    panel_reference = panel
                elif panel != panel_reference:
                    raise RuntimeError('Ablation split or sample panel changed')
                ordered = [by_sample[s] for s in sorted(by_sample)]
                y = np.asarray([ENV.index(r['true_label']) for r in ordered])
                p = np.asarray([[float(r[f'prob_{label}']) for label in ENV] for r in ordered])
                if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-4):
                    raise RuntimeError('Invalid class probabilities')
                scores.append({'method': args.method, 'depth': depth,
                               'train_replicate': train_rep, 'test_replicate': test_rep,
                               'macro_f1': float(f1_score(y, p.argmax(axis=1),
                                                          labels=np.arange(5), average='macro',
                                                          zero_division=0)), 'n_samples': 150})
            if depth == 2000:
                first = by_rep[1]
                for rep in range(2, 11):
                    if set(by_rep[rep]) != set(first):
                        raise RuntimeError('Full-depth repeated test panels differ')
                    for sample in first:
                        fields = ('true_label', 'predicted_label',
                                  *(f'prob_{label}' for label in ENV))
                        if any(by_rep[rep][sample][field] != first[sample][field]
                               for field in fields):
                            raise RuntimeError('Full-depth repeated test predictions differ')
    summary = []
    for depth in source.DEPTHS:
        cells = [r for r in scores if r['depth'] == depth]
        expected = 1 if depth == 2000 else 100
        if len(cells) != expected:
            raise RuntimeError(f'Incomplete 10x10 score matrix: {depth}')
        model_means = [float(np.mean([r['macro_f1'] for r in cells
                                      if r['train_replicate'] == train_rep]))
                       for train_rep in ((1,) if depth == 2000 else range(1, 11))]
        summary.append({'method': args.method, 'depth': depth,
                        'mean_macro_f1': float(np.mean(model_means)),
                        'model_mean_sd': (float(np.std(model_means, ddof=1))
                                          if depth < 2000 else ''),
                        'n_train_models': len(model_means),
                        'n_test_subsets_per_model': 1 if depth == 2000 else 10})
    output = args.out_dir / args.method
    output.mkdir(parents=True, exist_ok=True)
    source.write_tsv_immutable(output / 'all_scores.tsv', scores)
    source.write_tsv_immutable(output / 'summary.tsv', summary)
    source.write_json_immutable(output / 'COMPLETE.json', {
        'method': args.method,
        'protocol': 'source-selected paired ablation, 10x10 lower depths, one 2000 endpoint',
        'unit_prediction_sha256': hashes,
        'all_scores_sha256': source.sha256_file(output / 'all_scores.tsv'),
        'summary_sha256': source.sha256_file(output / 'summary.tsv'),
        'script_sha256': source.sha256_file(Path(__file__)),
    })
    print(output / 'summary.tsv')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Make four manuscript-ready fusion rows from completed sixfold OOF outputs."""
from __future__ import annotations

import os

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score

ROOT = Path(os.environ["PROJECT_ROOT"])
BASE = ROOT / 'embedding_results/method_benchmark_data_20260503/analyses/final_fusion_2000_v1/genus'
ENV = ('Freshwater', 'Gut', 'Marine', 'Soil', 'Wastewater')


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def write(path: Path, values: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in values for key in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t')
        writer.writeheader()
        writer.writerows(values)


def main() -> None:
    all_rows = []
    selections = []
    source = {}
    for model in ('xgb', 'abmil'):
        for fold in range(1, 7):
            folder = BASE / model / f'outer_fold_{fold:02d}' if model == 'xgb' else BASE / 'abmil' / f'outer_fold_{fold:02d}'
            complete_path = folder / 'COMPLETE.json'
            if not complete_path.is_file():
                raise RuntimeError(f'Incomplete fusion fold: {complete_path}')
            complete = json.loads(complete_path.read_text())
            for name, digest in complete['artifacts'].items():
                if sha(folder / name) != digest:
                    raise RuntimeError(f'Changed fusion artifact: {folder / name}')
            source[str(complete_path)] = sha(complete_path)
            pred = read(folder / 'outer_predictions.tsv')
            if len(pred) != 50:
                raise RuntimeError(f'Expected 25 samples × 2 policies: {folder}')
            for policy in ('feature', 'probability'):
                subset = [row for row in pred if row['policy'] == policy]
                if len(subset) != 25 or len({row['sample_id'] for row in subset}) != 25:
                    raise RuntimeError(f'Incomplete fusion policy: {model}/{fold}/{policy}')
                for row in subset:
                    p = np.asarray([float(row[f'prob_{env}']) for env in ENV])
                    if not np.all(np.isfinite(p)) or not np.isclose(p.sum(), 1, atol=1e-4):
                        raise RuntimeError(f'Invalid prediction: {model}/{fold}/{row["sample_id"]}')
                    if row['predicted_label'] != ENV[int(p.argmax())]:
                        raise RuntimeError('Predicted class mismatch')
                    all_rows.append({'model': model, 'outer_fold': fold,
                                     **{key: value for key, value in row.items()
                                        if key not in ('fold', 'outer_fold')}})
                selected = {row['selected_strategy'] for row in subset}
                if len(selected) != 1:
                    raise RuntimeError('Fusion strategy must be fold-level, not sample-level')
                selections.append({'model': model, 'policy': policy, 'outer_fold': fold,
                                   'selected_strategy': next(iter(selected))})
    baseline = {(row['sample_id'], row['true_label']) for row in all_rows if row['model'] == 'xgb' and row['policy'] == 'feature'}
    if len(baseline) != 150:
        raise RuntimeError('Expected 150 unique XGB outer samples')
    summary = []
    for model in ('xgb', 'abmil'):
        for policy in ('feature', 'probability'):
            subset = [row for row in all_rows if row['model'] == model and row['policy'] == policy]
            if len(subset) != 150 or {(row['sample_id'], row['true_label']) for row in subset} != baseline:
                raise RuntimeError(f'Cross-method OOF sample panel mismatch: {model}/{policy}')
            subset.sort(key=lambda row: row['sample_id'])
            y = np.asarray([ENV.index(row['true_label']) for row in subset])
            p = np.asarray([[float(row[f'prob_{env}']) for env in ENV] for row in subset])
            summary.append({'model': model, 'fusion': policy, 'depth': 2000, 'n_samples': len(subset),
                            'outer_folds': 6,
                            'accuracy': float(accuracy_score(y, p.argmax(1))),
                            'macro_f1': float(f1_score(y, p.argmax(1), labels=np.arange(5), average='macro', zero_division=0)),
                            'macro_auroc': float(roc_auc_score(y, p, labels=np.arange(5), multi_class='ovr', average='macro')),
                            'log_loss': float(log_loss(y, p / p.sum(1, keepdims=True), labels=np.arange(5)))})
    output = BASE / 'main_table_fusion_2000.tsv'
    complete = BASE / 'MAIN_TABLE_FUSION_COMPLETE.json'
    identity = {'schema': 1, 'source_complete_sha256': source, 'implementation_sha256': sha(Path(__file__))}
    if complete.is_file():
        old = json.loads(complete.read_text())
        if (old['identity'] != identity or sha(output) != old['main_table_sha256'] or
                sha(BASE / 'selected_strategies_2000.tsv') != old['selections_sha256'] or
                sha(BASE / 'outer_predictions_2000.tsv') != old['predictions_sha256']):
            raise RuntimeError('Completed fusion main table changed')
        print(f'[SKIP] {output}')
        return
    write(output, summary)
    write(BASE / 'selected_strategies_2000.tsv', selections)
    write(BASE / 'outer_predictions_2000.tsv', all_rows)
    complete.write_text(json.dumps({'identity': identity, 'main_table_sha256': sha(output),
                                    'selections_sha256': sha(BASE / 'selected_strategies_2000.tsv'),
                                    'predictions_sha256': sha(BASE / 'outer_predictions_2000.tsv')},
                                   indent=2, sort_keys=True) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

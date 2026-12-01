#!/usr/bin/env python3
"""Score held-out ONT predictions for depth-matched training and testing."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t
from sklearn.metrics import f1_score

WORKSPACE = Path(os.environ.get("BENCHMARK_WORKSPACE", os.environ.get("PROJECT_ROOT", ".")))
ANALYSES = WORKSPACE / "embedding_results/method_benchmark_data_20260503/analyses"
FROZEN = ANALYSES / "ont_read_subsets"
TAXONOMY = ANALYSES / "ont_taxonomy_matched_depth/results"
ROOTS = {
    "taxonomy_xgb": (TAXONOMY, "xgb/family", "outer_predictions.tsv"),
    "taxonomy_elastic_net": (TAXONOMY, "elastic_net/species", "outer_predictions.tsv"),
    "taxonomy_abmil": (TAXONOMY, "taxonomy_abmil/species", "outer_predictions.tsv"),
    "evo2_abmil": (ANALYSES / "ont_evo2_depth/matched_10_train", "", "ensemble_predictions.tsv"),
    "gmm_soft_assignment": (ANALYSES / "ont_gmm_matched_depth/results", "gmm_soft_assignment", "outer_predictions.tsv"),
}
DEPTHS = (5, 10, 20, 50, 100, 300, 500, 1000, 1500, 2000)
ENV = ('Freshwater', 'Gut', 'Marine', 'Soil', 'Wastewater')


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rows(path: Path):
    with path.open(newline='') as f:
        yield from csv.DictReader(f, delimiter='\t')


def write(path: Path, data: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), delimiter='\t')
        writer.writeheader(); writer.writerows(data)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--method', choices=ROOTS, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    a = p.parse_args()
    root, sub, name = ROOTS[a.method]
    table = []
    unit_hashes = {}
    low_depth_sha = sha(FROZEN / "subsets_nine.tsv")
    full_depth_sha = sha(FROZEN / "subsets_2000.tsv")
    frozen_hashes = {d: full_depth_sha if d == 2000 else low_depth_sha for d in DEPTHS}
    panel_reference = None
    for depth in DEPTHS:
        train_reps = (1,) if depth == 2000 else range(1, 11)
        for train_rep in train_reps:
            predictions = defaultdict(dict)
            for fold in range(1, 7):
                directory = root/sub/f'depth_{depth:04d}'/f'train_rep_{train_rep:02d}'/f'outer_fold_{fold:02d}'
                if a.method == "evo2_abmil" and depth == 2000:
                    directory = ANALYSES / "ont_evo2_depth/units/depth_2000" / f"outer_fold_{fold:02d}"
                completion = directory/'COMPLETE.json'
                if not completion.is_file(): raise RuntimeError(f'Missing model completion: {directory}')
                done = json.loads(completion.read_text())
                run = (json.loads((directory/'run_manifest.json').read_text()) if a.method == 'evo2_abmil'
                       else done['identity'])
                if int(run['depth']) != depth or int(run['outer_fold']) != fold or int(run['training_replicate']) != train_rep:
                    raise RuntimeError(f'Wrong model identity: {directory}')
                if not run.get('align_main', False) or run.get('test_replicates') != list(range(1, 11)):
                    raise RuntimeError(f'Changed fitting or test protocol: {directory}')
                expected_search = {
                    'taxonomy_xgb': ('xgb_random_trials', 64),
                    'taxonomy_elastic_net': ('enet_max_iter', 20000),
                    'taxonomy_abmil': ('primary_trials', 28),
                    'evo2_abmil': ('primary_trials', 56),
                    'gmm_soft_assignment': ('candidate_count', 612),
                }
                search_key, search_value = expected_search[a.method]
                if run.get(search_key) != search_value:
                    raise RuntimeError(f'Changed search budget: {directory}')
                if frozen_hashes[depth] not in run['inputs'].values():
                    raise RuntimeError(f'Different frozen read subset: {directory}')
                path = directory/name
                if not path.is_file(): raise RuntimeError(f'Missing predictions: {path}')
                expected = (done['ensemble_predictions_sha256'] if a.method == 'evo2_abmil'
                            else done['artifacts'][name] if 'artifacts' in done else None)
                observed = sha(path)
                if expected is not None and observed != expected:
                    raise RuntimeError(f'Prediction hash mismatch: {path}')
                unit_hashes[str(path)] = observed
                local = list(rows(path))
                if len(local) != 250: raise RuntimeError(f'Expected 25 samples x 10 tests: {path}')
                for row in local:
                    rep = int(row['replicate'])
                    if not 1 <= rep <= 10 or int(row['outer_fold']) != fold or int(row['depth']) != depth:
                        raise RuntimeError(f'Bad prediction metadata: {path}')
                    sample = row['sample_id']
                    if sample in predictions[rep]: raise RuntimeError(f'Duplicate sample: {path}/{sample}')
                    predictions[rep][sample] = row
            if depth == 2000:
                first = predictions[1]
                for duplicate_rep in range(2, 11):
                    duplicate = predictions[duplicate_rep]
                    if set(duplicate) != set(first):
                        raise RuntimeError('Full-depth test panels differ')
                    for sample in first:
                        fields = ('true_label', 'predicted_label', *(f'prob_{env}' for env in ENV))
                        if any(first[sample][field] != duplicate[sample][field] for field in fields):
                            raise RuntimeError('Full-depth test predictions differ despite identical reads')
            unique_test_reps = (1,) if depth == 2000 else range(1, 11)
            for test_rep in unique_test_reps:
                by_sample = predictions[test_rep]
                if len(by_sample) != 150: raise RuntimeError(f'Incomplete OOF panel: {a.method}/{depth}/{train_rep}/{test_rep}')
                panel = {s: (r['true_label'], int(r['outer_fold'])) for s, r in by_sample.items()}
                if panel_reference is None: panel_reference = panel
                elif panel != panel_reference: raise RuntimeError('Fold or sample mapping changed')
                ordered = [by_sample[s] for s in sorted(by_sample)]
                y = np.array([ENV.index(r['true_label']) for r in ordered])
                probs = np.array([[float(r[f'prob_{env}']) for env in ENV] for r in ordered])
                if not np.isfinite(probs).all() or (probs < 0).any() or not np.allclose(probs.sum(axis=1), 1, atol=1e-4):
                    raise RuntimeError('Invalid probabilities')
                score = float(f1_score(y, probs.argmax(axis=1), labels=np.arange(5), average='macro', zero_division=0))
                table.append({'method': a.method, 'depth': depth, 'train_replicate': train_rep,
                              'test_replicate': test_rep, 'macro_f1': score, 'n_samples': 150})
    summary = []
    for depth in DEPTHS:
        cells = [r for r in table if r['depth'] == depth]
        n_tests = 1 if depth == 2000 else 10
        n_train = 1 if depth == 2000 else 10
        grid = np.full((n_train, n_tests), np.nan, dtype=np.float64)
        for row in cells:
            grid[int(row['train_replicate'])-1, int(row['test_replicate'])-1] = float(row['macro_f1'])
        if len(cells) != n_train*n_tests or not np.isfinite(grid).all():
            raise RuntimeError(f'Incomplete score matrix: {a.method}/{depth}')
        model_means = grid.mean(axis=1).tolist()
        mean = float(np.mean(model_means))
        if depth == 2000:
            sd = ci_low = ci_high = t_low = t_high = None
            draws = 0
        else:
            sd = float(np.std(model_means, ddof=1))
            half = float(t.ppf(.975, 9) * sd / math.sqrt(10))
            t_low, t_high = mean-half, mean+half
            seed_key = "gmm_anchor" if a.method == "gmm_soft_assignment" else a.method
            seed = int.from_bytes(hashlib.sha256(f'{seed_key}:{depth}:two_way_bootstrap'.encode()).digest()[:8], 'big')
            rng = np.random.default_rng(seed)
            train_draw = rng.integers(0, 10, size=(20000, 10))
            test_draw = rng.integers(0, 10, size=(20000, 10))
            bootstrap = grid[train_draw[:, :, None], test_draw[:, None, :]].mean(axis=(1, 2))
            ci_low, ci_high = (float(v) for v in np.quantile(bootstrap, [.025, .975]))
            draws = 20000
        summary.append({'method': a.method, 'depth': depth, 'mean_macro_f1': mean,
                        'model_mean_sd': sd, 'ci95_low': ci_low,
                        'ci95_high': ci_high, 'model_mean_t_ci95_low': t_low,
                        'model_mean_t_ci95_high': t_high, 'n_train_models': n_train,
                        'n_test_subsets_per_model': n_tests, 'bootstrap_draws': draws})
    target = a.out_dir/a.method
    target.mkdir(parents=True, exist_ok=True)
    write(target/'all_scores.tsv', table)
    write(target/'summary.tsv', summary)
    complete = {'method': a.method, 'protocol': '10 training fits x 10 lower-depth test subsets; 1 full-depth fit x 1 unique test set',
                'frozen_manifest_sha256_by_depth': frozen_hashes,
                'unit_prediction_sha256': unit_hashes,
                'scores_sha256': sha(target/'all_scores.tsv'),
                'summary_sha256': sha(target/'summary.tsv'), 'script_sha256': sha(Path(__file__))}
    (target/'COMPLETE.json').write_text(json.dumps(complete, indent=2, sort_keys=True)+'\n')
    print(json.dumps({'method': a.method, 'depths': len(summary), 'cells': len(table)}))


if __name__ == '__main__': main()

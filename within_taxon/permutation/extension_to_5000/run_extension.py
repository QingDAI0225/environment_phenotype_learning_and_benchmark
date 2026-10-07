#!/usr/bin/env python3
"""Continue the accepted 11-C joint BioProject null from 1,000 to 5,000 maps.

The first 1,000 maps and fits remain immutable. Preparation replays their
original PCG64 stream and verifies each accepted map before writing only maps
1,001–5,000. New fits reuse the frozen eleven-C fitter and plan builder.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
import run_final as prior  # noqa: E402

FIRST = 1000
LAST = 5000
N_NEW = LAST - FIRST
EXPECTED_CPU = 'Intel(R) Xeon(R) Platinum 8462Y+'


def sha(path: Path) -> str:
    return prior.sha(path)


def read(path: Path) -> list[dict[str, str]]:
    return prior.read(path)


def write(path: Path, records: list[dict]) -> None:
    prior.write(path, records)


def extension_protocol() -> dict:
    path = HERE / 'EXTENSION_PROTOCOL.json'
    spec = json.loads(path.read_text())
    if (spec['original_n_permutations'], spec['extended_n_permutations']) != (FIRST, LAST):
        raise RuntimeError('The fixed extension count changed')
    if spec['old_base_seed'] != prior.old.SEED:
        raise RuntimeError('Original random seed changed')
    fixed = {
        'original_frozen_protocol': BASE / 'FROZEN_PROTOCOL.json',
        'original_final_audit': BASE / 'FINAL_AUDIT.json',
        'original_global_null': BASE / 'global_null.tsv',
        'original_global_test': BASE / 'global_test.tsv',
        'original_project_maps': prior.OLD / 'project_label_maps.tsv',
        'original_map_audit': prior.OLD / 'MAPS_COMPLETE.json',
        'original_fit_source': BASE / 'run_final.py',
        'original_joint_source': prior.PROJECT / 'scripts/within_taxon_joint_project_permutation.py',
        'original_plan_source': prior.PROJECT / 'scripts/within_taxon_project_nested.py',
        'original_classifier_source': prior.PROJECT / 'scripts/within_taxon_project_nested_fit.py',
    }
    for name, path in fixed.items():
        if sha(path) != spec['frozen_input_sha256'][name]:
            raise RuntimeError(f'Frozen original input changed: {name}')
    if not json.loads((BASE / 'FINAL_AUDIT.json').read_text())['complete']:
        raise RuntimeError('Original 1,000-permutation audit is incomplete')
    return spec


def ready() -> tuple[dict, list[dict], list[dict], dict[str, str], dict]:
    spec = extension_protocol()
    original_protocol, pool, depths, project_env = prior.ready()
    marker = json.loads((HERE / 'READY.json').read_text())
    if (not marker['complete'] or marker['protocol_sha256'] != sha(HERE / 'EXTENSION_PROTOCOL.json')
        or marker['source_sha256'] != sha(Path(__file__))
        or marker['fit_slurm_sha256'] != sha(HERE / 'fit.slurm')
        or marker['additional_maps_sha256'] != sha(HERE / 'additional_project_label_maps.tsv')):
        raise RuntimeError('Extension preparation/source/maps changed')
    if original_protocol['observed_statistics'] != spec['observed_statistics']:
        raise RuntimeError('Observed statistics changed')
    return spec, pool, depths, project_env, marker


def prepare() -> None:
    spec = extension_protocol()
    original_protocol, pool, depths, project_env = prior.ready()
    if (HERE / 'READY.json').exists():
        ready()
        print('[SKIP] 5,000-map extension already prepared')
        return
    if original_protocol['observed_statistics'] != spec['observed_statistics']:
        raise RuntimeError('Observed statistic changed')
    existing = read(prior.OLD / 'project_label_maps.tsv')
    projects = sorted(project_env)
    if len(existing) != FIRST * len(projects) or len(projects) != 40:
        raise RuntimeError('Original 1,000 maps are incomplete')
    original = [tuple(row['permuted_environment'] for row in existing[i*40:(i+1)*40])
                for i in range(FIRST)]
    if any([row['source_bioproject_accession'] for row in existing[i*40:(i+1)*40]] != projects
           for i in range(FIRST)):
        raise RuntimeError('Original map project order changed')
    keys = [(r['cohort'], r['taxid']) for r in depths]
    labels = np.array([project_env[p] for p in projects])
    rng = np.random.default_rng(prior.old.SEED)
    seen = {tuple(labels)}
    additional = []
    accepted = 0
    rejected = 0
    rejected_at_first = None
    while accepted < LAST:
        permuted = tuple(rng.permutation(labels))
        if permuted in seen:
            continue
        seen.add(permuted)
        mapping = dict(zip(projects, permuted))
        if prior.old.make_plan(pool, mapping, keys) is None:
            rejected += 1
            continue
        accepted += 1
        if accepted <= FIRST:
            if permuted != original[accepted - 1]:
                raise RuntimeError(f'Original random stream differs at map {accepted}')
            if accepted == FIRST:
                rejected_at_first = rejected
                if rejected != spec['original_rejected_candidates']:
                    raise RuntimeError('Original accepted/rejected stream differs')
        else:
            additional.extend({
                'permutation': accepted,
                'source_bioproject_accession': p,
                'original_environment': project_env[p],
                'permuted_environment': mapping[p],
            } for p in projects)
        if accepted % 250 == 0:
            print(json.dumps({'accepted': accepted, 'rejected': rejected}), flush=True)
    if len(additional) != N_NEW * 40 or rejected_at_first is None:
        raise RuntimeError('Additional map count incorrect')
    path = HERE / 'additional_project_label_maps.tsv'
    if path.exists():
        raise RuntimeError('Unaccepted additional map file already exists')
    write(path, additional)
    marker = {
        'complete': True, 'n_original': FIRST, 'n_additional': N_NEW, 'n_total': LAST,
        'seed': prior.old.SEED, 'original_rejected_candidates': rejected_at_first,
        'total_rejected_candidates': rejected,
        'prefix_verified_map_by_map': True,
        'no_duplicate_permutations': True,
        'original_maps_sha256': sha(prior.OLD / 'project_label_maps.tsv'),
        'additional_maps_sha256': sha(path),
        'protocol_sha256': sha(HERE / 'EXTENSION_PROTOCOL.json'),
        'source_sha256': sha(Path(__file__)),
        'fit_slurm_sha256': sha(HERE / 'fit.slurm'),
    }
    (HERE / 'READY.json').write_text(json.dumps(marker, indent=2, sort_keys=True) + '\n')
    print(json.dumps(marker, indent=2), flush=True)


def fit(number: int) -> None:
    if not FIRST < number <= LAST:
        raise RuntimeError('Only new permutation numbers 1001–5000 may be fitted')
    spec, pool, depths, project_env, marker = ready()
    dest = HERE / 'units' / f'perm_{number:04d}'
    complete_path = dest / 'COMPLETE.json'
    if complete_path.exists():
        done = json.loads(complete_path.read_text())
        if (done['source_sha256'] == sha(Path(__file__))
            and done['additional_maps_sha256'] == marker['additional_maps_sha256']
            and all(sha(dest / name) == digest for name, digest in done['outputs'].items())):
            print(f'[SKIP] {dest}')
            return
        raise RuntimeError(f'Existing permutation changed: {number}')
    maps = read(HERE / 'additional_project_label_maps.tsv')
    mapping = {r['source_bioproject_accession']: r['permuted_environment']
               for r in maps if int(r['permutation']) == number}
    if (len(mapping) != 40 or set(mapping) != set(project_env)
        or Counter(mapping.values()) != Counter(project_env.values())):
        raise RuntimeError(f'Invalid joint mapping: {number}')
    keys = [(r['cohort'], r['taxid']) for r in depths]
    plan = prior.old.make_plan(pool, mapping, keys)
    if plan is None or len(plan) != 29:
        raise RuntimeError('Additional map lost its feasible nested plan')
    prepared = json.loads((prior.PARENT / 'PREPARE_COMPLETE.json').read_text())
    matrices = {}
    for cohort in ('panel', 'broad'):
        path = prior.fit_code.SOURCES[cohort] / 'evo2_l2.npy'
        if sha(path) != prepared['source_feature_hashes'][cohort]['evo2_l2.npy']:
            raise RuntimeError(f'Evo2 matrix changed: {cohort}')
        matrices[cohort] = np.load(path, mmap_mode='r')
    scores, selections = [], []
    warning_count = 0
    for task in depths:
        cohort, taxid = task['cohort'], task['taxid']
        unit = plan[(cohort, taxid)]
        outer_scores = []
        for split, (outer, inner) in enumerate(unit['splits'], 1):
            c, trials, warnings_inner = prior.fit_code.tune(
                matrices[cohort], inner, unit['labels'], f'{cohort}|{taxid}|{split}|evo2')
            selected = next(row for row in trials if row['C'] == c)
            predicted, _, warnings_outer = prior.fit_code.fit_predict(
                matrices[cohort], outer['train'], outer['test'], c, unit['labels'])
            warning_count += warnings_inner + warnings_outer
            outer_scores.append(prior.fit_code.score(outer['test'], predicted, unit['labels'])[0])
            selections.append({'permutation': number, 'cohort': cohort, 'taxid': taxid,
                               'outer_split': split, 'selected_C': c,
                               'selected_inner_BA': selected['mean_inner_balanced_accuracy'],
                               'n_inner_splits': len(inner)})
        ba = float(np.mean(outer_scores))
        chance = 1 / len(unit['labels'])
        scores.append({'permutation': number, 'cohort': cohort, 'taxid': taxid,
                       'n_environments': len(unit['labels']), 'n_outer_splits': len(unit['splits']),
                       'train_reads_per_environment': unit['train_n'],
                       'test_reads_per_environment': unit['test_n'],
                       'balanced_accuracy': ba, 'chance': chance,
                       'improvement': ba - chance,
                       'normalized_improvement': (ba - chance) / (1 - chance)})
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / 'taxon_scores.tsv', scores)
    write(dest / 'selected_c.tsv', selections)
    done = {
        'complete': True, 'permutation': number, 'n_taxa': len(scores),
        'n_outer_fits': len(selections), 'grid': prior.fit_code.C_GRID,
        'convergence_warnings': warning_count,
        'cpu_model': prior.cpu_model(), 'node': platform.node(),
        'protocol_sha256': sha(HERE / 'EXTENSION_PROTOCOL.json'),
        'ready_sha256': sha(HERE / 'READY.json'),
        'additional_maps_sha256': marker['additional_maps_sha256'],
        'fit_slurm_sha256': sha(HERE / 'fit.slurm'),
        'source_sha256': sha(Path(__file__)),
        'outputs': {name: sha(dest / name) for name in ('taxon_scores.tsv', 'selected_c.tsv')},
    }
    complete_path.write_text(json.dumps(done, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'permutation': number, 'n_outer_fits': len(selections),
                      'convergence_warnings': warning_count}), flush=True)


def aggregate() -> None:
    spec, _pool, depths, _project_env, marker = ready()
    original_audit = json.loads((BASE / 'FINAL_AUDIT.json').read_text())
    for name, digest in original_audit['outputs'].items():
        if sha(BASE / name) != digest:
            raise RuntimeError(f'Original 1,000-permutation output changed: {name}')
    original = read(BASE / 'global_null.tsv')
    if len(original) != FIRST or [int(r['permutation']) for r in original] != list(range(1, FIRST + 1)):
        raise RuntimeError('Original null table is incomplete')
    original = [{key: (int(value) if key == 'permutation' else float(value))
                 for key, value in row.items()} for row in original]
    names = [spec['primary_statistic'], *spec['sensitivity_statistics']]
    expected_taxa = {(r['cohort'], r['taxid']) for r in depths}
    added = []
    hashes = {}
    warnings = 0
    cpu_models = set()
    for number in range(FIRST + 1, LAST + 1):
        dest = HERE / 'units' / f'perm_{number:04d}'
        complete_path = dest / 'COMPLETE.json'
        done = json.loads(complete_path.read_text())
        if (not done['complete'] or done['permutation'] != number or done['n_taxa'] != 29
            or done['protocol_sha256'] != sha(HERE / 'EXTENSION_PROTOCOL.json')
            or done['ready_sha256'] != sha(HERE / 'READY.json')
            or done['additional_maps_sha256'] != marker['additional_maps_sha256']
            or done['fit_slurm_sha256'] != sha(HERE / 'fit.slurm')
            or done['source_sha256'] != sha(Path(__file__))
            or tuple(done['grid']) != tuple(spec['logistic_c_grid'])):
            raise RuntimeError(f'Additional unit failed audit: {number}')
        cpu_models.add(done['cpu_model'])
        for name, digest in done['outputs'].items():
            if sha(dest / name) != digest:
                raise RuntimeError(f'Additional unit output changed: {number}/{name}')
        scores = read(dest / 'taxon_scores.tsv')
        chosen = read(dest / 'selected_c.tsv')
        if len(scores) != 29 or {(r['cohort'], r['taxid']) for r in scores} != expected_taxa:
            raise RuntimeError(f'Taxon set differs for {number}')
        if len(chosen) != sum(int(r['n_outer_splits']) for r in scores):
            raise RuntimeError(f'Missing inner C selections for {number}')
        if any(float(r['selected_C']) not in prior.fit_code.C_GRID for r in chosen):
            raise RuntimeError(f'C outside frozen grid for {number}')
        values = [(float(r['improvement']), float(r['normalized_improvement'])) for r in scores]
        added.append({'permutation': number, **prior.statistic(values)})
        hashes[str(number)] = sha(complete_path)
        warnings += done['convergence_warnings']
    if cpu_models != {EXPECTED_CPU}:
        raise RuntimeError(f'Additional CPUs differ from frozen observed fit: {sorted(cpu_models)}')
    null = original + added
    if len(null) != LAST:
        raise RuntimeError('Combined null has incorrect size')
    observed = spec['observed_statistics']
    tests = []
    for name in names:
        values = np.asarray([float(row[name]) for row in null])
        value = float(observed[name])
        n_ge = int(np.sum(values >= value))
        tests.append({'role': 'primary' if name == spec['primary_statistic'] else 'sensitivity',
                      'statistic': name, 'observed': value,
                      'null_mean': float(values.mean()),
                      'null_q95': float(np.quantile(values, .95)),
                      'null_q99': float(np.quantile(values, .99)),
                      'null_max': float(values.max()),
                      'n_null_ge_observed': n_ge,
                      'empirical_one_sided_p': (1 + n_ge) / (LAST + 1)})
    write(HERE / 'global_null_5000.tsv', null)
    write(HERE / 'global_test_5000.tsv', tests)
    report = {
        'complete': True, 'n_original': FIRST, 'n_additional': N_NEW, 'n_total': LAST,
        'extension_reason': 'Monte Carlo precision near 0.05, determined after original 1,000-result review',
        'primary_statistic': spec['primary_statistic'],
        'primary_alpha_one_sided': spec['primary_alpha_one_sided'],
        'primary_p': tests[0]['empirical_one_sided_p'],
        'primary_reject_at_alpha': tests[0]['empirical_one_sided_p'] < spec['primary_alpha_one_sided'],
        'original_primary_p': original_audit['primary_p'],
        'original_final_audit_sha256': sha(BASE / 'FINAL_AUDIT.json'),
        'original_null_sha256': sha(BASE / 'global_null.tsv'),
        'prefix_verified_map_by_map': marker['prefix_verified_map_by_map'],
        'additional_maps_sha256': marker['additional_maps_sha256'],
        'protocol_sha256': sha(HERE / 'EXTENSION_PROTOCOL.json'),
        'ready_sha256': sha(HERE / 'READY.json'),
        'source_sha256': sha(Path(__file__)),
        'fit_slurm_sha256': sha(HERE / 'fit.slurm'),
        'additional_cpu_models': sorted(cpu_models),
        'original_convergence_warnings': original_audit['convergence_warnings'],
        'additional_convergence_warnings': warnings,
        'additional_complete_sha256': hashes,
        'outputs': {name: sha(HERE / name) for name in ('global_null_5000.tsv', 'global_test_5000.tsv')},
    }
    (HERE / 'EXTENSION_FINAL_AUDIT.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps(tests, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('prepare', 'fit', 'aggregate'))
    parser.add_argument('--permutation', type=int)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare()
    elif args.command == 'fit':
        if args.permutation is None:
            raise RuntimeError('fit requires --permutation')
        fit(args.permutation)
    else:
        aggregate()

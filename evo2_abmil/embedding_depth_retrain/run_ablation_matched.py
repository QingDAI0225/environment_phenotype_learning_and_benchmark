#!/usr/bin/env python3
"""Paired mean-pooling/TNF refits of the selected Evo2 ABMIL depth models.

No ablation-specific search is performed. Each unit changes only pooling or
fragment representation relative to its completed Evo2 ABMIL source unit.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

import run_matched as source


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=('mean_pooling', 'tnf_abmil'), required=True)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--run-index", type=Path)
    parser.add_argument("--asset-manifest", type=Path)
    parser.add_argument('--full-depth-root', type=Path, help='Full-depth units written by run.py')
    parser.add_argument('--selected-root', type=Path, required=True)
    parser.add_argument('--subset-manifest', type=Path, required=True)
    parser.add_argument('--tnf-root', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--outer-fold', type=int, choices=range(1, 7), required=True)
    parser.add_argument('--depth', type=int, choices=source.DEPTHS, required=True)
    parser.add_argument('--train-replicate', type=int, choices=range(1, 11), required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    args.align_main = True
    args.trials = 56
    if args.depth == 2000 and args.train_replicate != 1:
        parser.error('At 2000 fragments there is one unique training read set')
    return args


def load_tnf(root: Path, required: dict[str, set[str]]) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, str]]:
    bags = {}
    hashes = {}
    for sample, wanted in sorted(required.items()):
        path = root / 'samples' / f'{sample}.npz'
        marker = root / 'complete' / f'{sample}.json'
        recorded = json.loads(marker.read_text())
        digest = source.sha256_file(path)
        if digest != recorded['output_sha256']:
            raise RuntimeError(f'TNF cache changed: {path}')
        with np.load(path, allow_pickle=False) as data:
            matrix = data['features'].astype(np.float32, copy=False)
            read_ids = [str(x) for x in data['read_ids']]
        if matrix.shape != (2000, 136) or len(set(read_ids)) != 2000 or not wanted <= set(read_ids):
            raise RuntimeError(f'TNF read identity or shape mismatch: {path}')
        lookup = dict(zip(read_ids, matrix))
        bags[sample] = {read_id: lookup[read_id] for read_id in wanted}
        hashes[str(path.resolve())] = digest
        hashes[str(marker.resolve())] = source.sha256_file(marker)
    return bags, hashes


def selection_unit(matched_root: Path, full_depth_root: Path | None, depth: int, replicate: int, fold: int) -> Path:
    directory = matched_root / f'depth_{depth:04d}' / f'train_rep_{replicate:02d}'
    if depth == 2000:
        if replicate != 1:
            raise ValueError("Full depth has one training set")
        full = (full_depth_root or matched_root.parent / "units") / "depth_2000"
        if full_depth_root is not None or full.exists() or not directory.exists():
            directory = full
    return directory / f'outer_fold_{fold:02d}'


def checked_source(args: argparse.Namespace):
    src = selection_unit(args.selected_root, args.full_depth_root, args.depth, args.train_replicate, args.outer_fold)
    done = json.loads((src / 'COMPLETE.json').read_text())
    run_path = src / 'run_manifest.json'
    selected_path = src / 'selected_candidate.json'
    if done['run_manifest_sha256'] != source.sha256_file(run_path):
        raise RuntimeError(f'Source run manifest changed: {src}')
    if done['selected_candidate_sha256'] != source.sha256_file(selected_path):
        raise RuntimeError(f'Source selected candidate changed: {src}')
    run = json.loads(run_path.read_text())
    if (run['depth'] != args.depth or run['outer_fold'] != args.outer_fold or
            run['training_replicate'] != args.train_replicate or
            run['primary_trials'] != 56 or not run['align_main']):
        raise RuntimeError(f'Source selection protocol differs: {src}')
    selected = json.loads(selected_path.read_text())
    if selected['candidate']['pooling_type'] not in ('attention', 'attention_gated'):
        raise RuntimeError(f'Source is not attention pooling: {src}')
    return src, selected, {str(p.resolve()): source.sha256_file(p)
                           for p in (src / 'COMPLETE.json', run_path, selected_path)}


def raw_bags(args, core, source_run, required):
    # The frozen read IDs must map to the same original 4-kb fragments for both modes.
    paths = source.file_map(core, required)
    if args.method == 'tnf_abmil':
        return load_tnf(args.tnf_root, required)
    identities = source.asset_identities(
        Path(source_run['embedding']['asset_manifest']),
        {p for sample in paths.values() for p in sample.values()},
    )
    bags = source.load_bags(paths, identities, normalize=False)
    return bags, {str(p.resolve()): digest for p, (_, digest) in identities.items()}


def main() -> None:
    args = arguments()
    if args.device == 'cuda' and not torch.cuda.is_available() and not args.validate_only:
        raise RuntimeError('CUDA requested but unavailable')
    src, selected, selection_hashes = checked_source(args)
    source_run, core, _, outer_train, outer_test, subsets, _, bound = source.load_bound_inputs(args)
    candidate = dict(selected['candidate'])
    if args.method == 'mean_pooling':
        candidate['pooling_type'] = 'mean'
        dim = source.effective_pca_dim(int(candidate['pca_dim']), args.depth)
        input_dim = 4096 if dim == 0 else dim
    else:
        # Evo2 PCA coordinates cannot be transferred to the 136 TNF coordinates.
        candidate['pca_dim'] = 0
        dim, input_dim = 0, 136
    if args.validate_only:
        print(json.dumps({'method': args.method, 'depth': args.depth,
                          'train_replicate': args.train_replicate, 'outer_fold': args.outer_fold,
                          'input_dim': input_dim, 'source': str(src)}, sort_keys=True))
        return
    train_required = {s: subsets[(args.train_replicate, s)] for s in outer_train}
    test_required = {s: set().union(*(subsets[(rep, s)] for rep in range(1, 11)))
                     for s in outer_test}
    train_raw, train_hashes = raw_bags(args, core, source_run, train_required)
    test_raw, test_hashes = raw_bags(args, core, source_run, test_required)
    labels = {s: source.ENV_ORDER.index(row['environment']) for s, row in core.items()}
    sample_key = {s: (row['environment'], row['benchmark_project_id'], s)
                  for s, row in core.items()}
    train_order = sorted(outer_train, key=sample_key.__getitem__)
    test_order = sorted(outer_test, key=sample_key.__getitem__)
    evo_normalize = args.method == 'mean_pooling'
    train_matrix, train_slices = source.ordered_matrix(train_raw, train_order,
                                                        normalize=evo_normalize)
    transformed_train, transform = source.fit_read_space(train_matrix, dim, True)
    if not dim:
        transformed_train = transform['scaler'].transform(train_matrix).astype(np.float32, copy=False)
    train_bags = [torch.from_numpy(transformed_train[train_slices[s]]) for s in train_order]
    train_y = np.asarray([labels[s] for s in train_order], dtype=np.int64)
    del train_matrix, train_raw, transformed_train
    test_matrix, test_slices = source.ordered_matrix(test_raw, test_order,
                                                     normalize=evo_normalize)
    if dim:
        transformed_test = source.apply_read_space(test_matrix, transform)[:, :dim]
    else:
        transformed_test = transform['scaler'].transform(test_matrix).astype(np.float32, copy=False)
    positions = {s: {read_id: test_slices[s].start + i
                     for i, read_id in enumerate(sorted(test_raw[s]))} for s in test_order}
    test_bags = {rep: [torch.from_numpy(transformed_test[
        [positions[s][read_id] for read_id in sorted(subsets[(rep, s)])]])
        for s in test_order] for rep in range(1, 11)}
    test_y = np.asarray([labels[s] for s in test_order], dtype=np.int64)
    output = (args.out_dir / args.method / f'depth_{args.depth:04d}' /
              f'train_rep_{args.train_replicate:02d}' / f'outer_fold_{args.outer_fold:02d}')
    output.mkdir(parents=True, exist_ok=True)
    identity = {'protocol': 'paired_selected_evo2_abmil_ablation',
                'method': args.method, 'depth': args.depth,
                'outer_fold': args.outer_fold, 'training_replicate': args.train_replicate,
                'test_replicates': list(range(1, 11)), 'align_main': True,
                'environment_lock_sha256': source.sha256_file(
                    Path(__file__).resolve().parents[2] / 'locks/evo2_abmil_conda_explicit.txt'),
                'source': selection_hashes, 'source_run': bound,
                'candidate': candidate, 'source_candidate': selected['candidate'],
                'selected_refit_epoch': int(selected['selected_refit_epoch']),
                'feature_sha256': train_hashes | test_hashes,
                'implementation': {str(p.resolve()): source.sha256_file(p) for p in (
                    Path(__file__), Path(source.__file__), Path(source.__file__).with_name('dataset.py'),
                    source.REFERENCE_ROOT / 'attention_mil/run_read_level_inference.py',
                    source.REFERENCE_ROOT / 'attention_mil/flexible_encoder_model.py',
                    source.REFERENCE_ROOT / 'attention_mil/run_nested_racing_trial.py',
                )}}
    if args.method == 'tnf_abmil':
        tnf_source = Path(__file__).with_name('precompute_tnf_sample.py')
        identity['implementation'][str(tnf_source.resolve())] = source.sha256_file(tnf_source)
    source.write_json_immutable(output / 'run_manifest.json', identity)
    manifest_sha = source.sha256_file(output / 'run_manifest.json')
    if (output / 'COMPLETE.json').is_file():
        done = json.loads((output / 'COMPLETE.json').read_text())
        if done['run_manifest_sha256'] != manifest_sha:
            raise RuntimeError(f'Completed ablation identity changed: {output}')
        for name, digest in done['artifacts'].items():
            if source.sha256_file(output / name) != digest:
                raise RuntimeError(f'Completed ablation artifact changed: {output / name}')
        print(f'[SKIP] {output}')
        return
    device = torch.device(args.device)
    seed_predictions = []
    for seed_index in (1, 2, 3):
        checkpoint = output / f'model_seed_{seed_index}.pt'
        prediction_path = output / f'seed_{seed_index}_predictions.tsv'
        unit_path = output / f'seed_{seed_index}_COMPLETE.json'
        if unit_path.is_file():
            done = json.loads(unit_path.read_text())
            if (done['run_manifest_sha256'] != manifest_sha or
                    done['model_sha256'] != source.sha256_file(checkpoint) or
                    done['predictions_sha256'] != source.sha256_file(prediction_path)):
                raise RuntimeError(f'Partial seed unit changed: {unit_path}')
            seed_predictions.extend(source.read_tsv(prediction_path))
            continue
        seed = source.stable_seed(1729, 'model_seed', seed_index)
        source.seed_everything(seed)
        model = source.make_model(source.model_args(candidate), input_dim)
        source.train_fixed_epochs(model, train_bags, None, train_y,
                                  int(selected['selected_refit_epoch']), 8,
                                  float(candidate['learning_rate']), float(candidate['weight_decay']),
                                  device, seed + args.outer_fold + 10000)
        tmp = checkpoint.with_name(f'.{checkpoint.name}.{os.getpid()}.tmp')
        torch.save({'state_dict': model.cpu().state_dict(), 'candidate': candidate,
                    'transform': transform, 'seed': seed,
                    'refit_epoch': int(selected['selected_refit_epoch']),
                    'depth': args.depth, 'outer_fold': args.outer_fold}, tmp)
        os.replace(tmp, checkpoint)
        model.to(device)
        unit_rows = []
        for rep in range(1, 11):
            p = source.evaluate_bags(model, test_bags[rep], None, test_y, 8, device)['probs']
            for i, sample in enumerate(test_order):
                unit_rows.append({'outer_fold': args.outer_fold, 'depth': args.depth,
                                  'replicate': rep, 'seed_index': seed_index,
                                  'sample_id': sample, 'true_label': core[sample]['environment'],
                                  **{field: float(p[i, j]) for j, field in enumerate(source.PROB_FIELDS)}})
        source.write_tsv_immutable(prediction_path, unit_rows)
        source.write_json_immutable(unit_path, {'run_manifest_sha256': manifest_sha,
            'model_sha256': source.sha256_file(checkpoint),
            'predictions_sha256': source.sha256_file(prediction_path),
            'gpu_name': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
            'gpu_capability': (list(torch.cuda.get_device_capability(0))
                               if device.type == 'cuda' else None)})
        seed_predictions.extend(unit_rows)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    ensemble, metrics = [], []
    for rep in range(1, 11):
        probs = []
        for sample in test_order:
            matching = [r for r in seed_predictions if int(r['replicate']) == rep and r['sample_id'] == sample]
            if len(matching) != 3:
                raise RuntimeError('Expected three independent seed predictions')
            p = np.mean([[float(r[field]) for field in source.PROB_FIELDS] for r in matching], axis=0)
            probs.append(p)
            ensemble.append({'outer_fold': args.outer_fold, 'depth': args.depth,
                             'replicate': rep, 'sample_id': sample,
                             'true_label': core[sample]['environment'],
                             'predicted_label': source.ENV_ORDER[int(p.argmax())],
                             **{field: float(p[j]) for j, field in enumerate(source.PROB_FIELDS)}})
        metrics.append({'outer_fold': args.outer_fold, 'depth': args.depth,
                        'replicate': rep, **source.performance(test_y, np.asarray(probs))})
    source.write_tsv_immutable(output / 'seed_predictions.tsv', seed_predictions)
    source.write_tsv_immutable(output / 'ensemble_predictions.tsv', ensemble)
    source.write_tsv_immutable(output / 'replicate_metrics.tsv', metrics)
    artifacts = {p.name: source.sha256_file(p) for p in output.glob('model_seed_*.pt')}
    artifacts.update({name: source.sha256_file(output / name) for name in
                      ('seed_predictions.tsv', 'ensemble_predictions.tsv', 'replicate_metrics.tsv')})
    source.write_json_immutable(output / 'COMPLETE.json',
                                {'run_manifest_sha256': manifest_sha, 'artifacts': artifacts})
    print(output)


if __name__ == '__main__':
    main()

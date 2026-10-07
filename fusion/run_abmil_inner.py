#!/usr/bin/env python3
"""Inner project held-out predictions from the accepted standalone ABMIL configs."""
from __future__ import annotations

import os

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

PACKAGE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PACKAGE / 'taxonomy/matched_depth_retrain'),
                str(PACKAGE / 'taxonomy/taxonomy_attention_mil'),
                str(PACKAGE / 'taxonomy/environment_attention_optuna'),
                str(PACKAGE / 'taxonomy/shared')]
from taxonomy_abmil import (bags, candidate_object, class_prior, load_rank,
                            train_args, vocabulary)  # noqa: E402
from run_nested_cv import train_candidate  # noqa: E402
from io_utils import stable_seed  # noqa: E402
from splits import split_sample_ids  # noqa: E402

sys.path[:0] = [str(PACKAGE / 'evo2_abmil/reference_source/attention_mil'),
                str(PACKAGE / 'evo2_abmil/reference_source/shared')]
from run_nested_racing_trial import make_model  # noqa: E402
from run_read_level_inference import (apply_read_space, evaluate_bags, fit_read_space,
                                      seed_everything, train_fixed_epochs)  # noqa: E402

ROOT = Path(os.environ["PROJECT_ROOT"])
DATA = ROOT / 'embedding_results/method_benchmark_data_20260503'
TAX = DATA / 'analyses/taxonomy_training_matched_fullpluspfp_v1'
GENUS = DATA / 'analyses/taxonomy_pinned_kraken_reproduction_v1/abmil/genus'
EMB = DATA / 'analyses/abmil_reconstructed_index_parity_v1/units/depth_2000'
PACKED = DATA / 'feature_cache/anchor_allocation_shift0_l20_4kb_l2_seed20260819_schema2'
SPLIT = DATA / 'analyses/abmil_main_reproduction_v1/source/metadata/core_project_nested_splits.tsv'
OUT = DATA / 'analyses/final_fusion_2000_v1/genus/abmil/standalone_inner'
ENV = ('Freshwater', 'Gut', 'Marine', 'Soil', 'Wastewater')
EMB_ENV = ('Gut', 'Soil', 'Marine', 'Freshwater', 'Wastewater')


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


def model_args(config: dict) -> SimpleNamespace:
    return SimpleNamespace(pooling_type=config['pooling_type'],
                           encoder_hidden_dim=config['encoder_hidden_dim'],
                           encoder_num_layers=config['encoder_num_layers'],
                           encoder_residual_mode=config['encoder_residual_mode'],
                           encoder_layer_norm=config['encoder_layer_norm'],
                           attention_hidden_dim=config['attention_hidden_dim'],
                           classifier_hidden_dim=config['classifier_hidden_dim'],
                           classifier_head_type=config['classifier_head_type'],
                           context_conditioning='none', context_hidden_dim=128,
                           dropout=config['dropout'])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--outer-fold', type=int, choices=range(1, 7), required=True)
    parser.add_argument('--inner-fold', type=int, choices=range(1, 6), required=True)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    fold, inner = args.outer_fold, args.inner_fold
    tax_source = GENUS / f'outer_fold_{fold:02d}'
    emb_source = EMB / f'outer_fold_{fold:02d}'
    for base in (tax_source, emb_source):
        if not (base / 'COMPLETE.json').is_file():
            raise RuntimeError(f'Incomplete accepted standalone model: {base}')
    meta = {row['biosample_accession']: row for row in tsv(PACKED / 'samples.tsv')}
    split = tsv(SPLIT)
    train = split_sample_ids(split, fold, inner, 'inner_train')
    val = split_sample_ids(split, fold, inner, 'inner_validation')
    if len(train) != 100 or len(val) != 25 or train & val or set(meta) != set(train) | set(val) | split_sample_ids(split, fold, 0, 'outer_test'):
        raise RuntimeError('Invalid canonical ABMIL inner sample panels')
    for field in ('benchmark_project_id', 'source_bioproject_accession'):
        if {meta[s][field] for s in train} & {meta[s][field] for s in val}:
            raise RuntimeError(f'{field} leakage')
    order = {sample: int(row['sample_index']) for sample, row in meta.items()}
    train_order = sorted(train, key=order.__getitem__)
    val_order = sorted(val, key=order.__getitem__)
    tax_selected_path = tax_source / 'selected_candidate.json'
    emb_selected_path = emb_source / 'selected_candidate.json'
    tax_choice = json.loads(tax_selected_path.read_text())
    emb_choice = json.loads(emb_selected_path.read_text())
    reports, report_hash = load_rank(TAX / 'reports_2000', 2000, train | val, range(1, 2), 'genus')
    identity = {'schema': 1, 'outer_fold': fold, 'inner_fold': inner,
                'tax_selected_sha256': sha(tax_selected_path),
                'emb_selected_sha256': sha(emb_selected_path),
                'tax_complete_sha256': sha(tax_source / 'COMPLETE.json'),
                'emb_complete_sha256': sha(emb_source / 'COMPLETE.json'),
                'packed_complete_sha256': sha(PACKED / 'COMPLETE.json'),
                'split_sha256': sha(SPLIT), 'report_sha256': report_hash,
                'implementation': {str(path): sha(path) for path in
                                   (Path(__file__), PACKAGE / 'taxonomy/matched_depth_retrain/taxonomy_abmil.py',
                                    PACKAGE / 'taxonomy/taxonomy_attention_mil/run_nested_cv.py',
                                    PACKAGE / 'evo2_abmil/reference_source/attention_mil/run_read_level_inference.py',
                                    PACKAGE / 'evo2_abmil/reference_source/attention_mil/run_nested_racing_trial.py')},
                'seed_protocol': 'accepted_three_seed_outer_refit_seed_per_inner_training_panel'}
    if args.validate_only:
        print(json.dumps({'outer': fold, 'inner': inner, 'train': len(train), 'validation': len(val),
                          'tax_epoch': tax_choice['selected_refit_epoch'],
                          'emb_epoch': emb_choice['selected_refit_epoch'],
                          'emb_pca_dim': emb_choice['candidate']['pca_dim']}))
        return
    output = OUT / f'outer_fold_{fold:02d}' / f'inner_{inner:02d}'
    complete = output / 'COMPLETE.json'
    if complete.is_file():
        old = json.loads(complete.read_text())
        if old['identity'] != identity or sha(output / 'predictions.tsv') != old['predictions_sha256']:
            raise RuntimeError(f'Completed ABMIL inner unit changed: {output}')
        print(f'[SKIP] {output}')
        return
    if not torch.cuda.is_available():
        raise RuntimeError('ABMIL inner training requires CUDA')
    device = torch.device('cuda')
    labels = {s: ENV.index(meta[s]['environment']) for s in train | val}
    vocab = vocabulary({s: reports[(1, s)] for s in train}, train)
    train_bags = bags(train_order, 1, reports, vocab, labels)
    prior = None if any(not bag['counts'].any() for bag in train_bags) else class_prior(train_order, labels)
    val_bags = bags(val_order, 1, reports, vocab, labels, prior)
    tax_candidate = candidate_object(json.loads(tax_choice['candidate_json']), tax_choice['trial_number'])
    tax_probs = []
    for seed_index in (1, 2, 3):
        seed = stable_seed('environment_taxonomy_optuna_outer_refit', fold,
                           stable_seed(1729, 'model_seed', seed_index))
        _, probability, _ = train_candidate(train_bags, val_bags, tax_candidate, seed,
                                            train_args(), device, select_checkpoint=False,
                                            fixed_epochs=int(tax_choice['selected_refit_epoch']))
        tax_probs.append(np.asarray(probability, dtype=np.float64))
    tax_mean = np.mean(tax_probs, axis=0)
    del tax_probs, train_bags, val_bags

    matrix = np.load(PACKED / 'embeddings.npy', mmap_mode='r')
    def raw(ids: list[str]) -> np.ndarray:
        return np.concatenate([np.asarray(matrix[int(meta[s]['row_start']):int(meta[s]['row_stop'])], dtype=np.float32)
                               for s in ids], axis=0)
    config = emb_choice['candidate']
    dim = int(config['pca_dim'])
    train_matrix, transform = fit_read_space(raw(train_order), dim, True)
    val_matrix = apply_read_space(raw(val_order), transform)
    emb_train = [torch.from_numpy(np.array(train_matrix[i * 2000:(i + 1) * 2000], copy=True))
                 for i in range(len(train_order))]
    emb_val = [torch.from_numpy(np.array(val_matrix[i * 2000:(i + 1) * 2000], copy=True))
               for i in range(len(val_order))]
    y_train = np.asarray([EMB_ENV.index(meta[s]['environment']) for s in train_order])
    y_val = np.asarray([EMB_ENV.index(meta[s]['environment']) for s in val_order])
    emb_probs = []
    for seed_index in (1, 2, 3):
        seed = stable_seed(1729, 'model_seed', seed_index)
        seed_everything(seed)
        model = make_model(model_args(config), dim if dim else 4096)
        train_fixed_epochs(model, emb_train, None, y_train,
                           int(emb_choice['selected_refit_epoch']), 8,
                           float(config['learning_rate']), float(config['weight_decay']),
                           device, seed + fold * 100 + inner + 10000)
        values = np.asarray(evaluate_bags(model, emb_val, None, y_val, 8, device)['probs'])
        emb_probs.append(values[:, [EMB_ENV.index(env) for env in ENV]])
        del model
    emb_mean = np.mean(emb_probs, axis=0)
    tax_map = dict(zip(val_order, tax_mean, strict=True))
    emb_map = dict(zip(val_order, emb_mean, strict=True))
    output.mkdir(parents=True, exist_ok=True)
    pred = [{'sample_id': sample, 'true_label': meta[sample]['environment'],
             **{f'tax_prob_{env}': float(tax_map[sample][i]) for i, env in enumerate(ENV)},
             **{f'emb_prob_{env}': float(emb_map[sample][i]) for i, env in enumerate(ENV)}}
            for sample in val_order]
    write_tsv(output / 'predictions.tsv', pred)
    complete.write_text(json.dumps({'identity': identity, 'predictions_sha256': sha(output / 'predictions.tsv')},
                                   indent=2, sort_keys=True) + '\n')
    print(json.dumps({'outer_fold': fold, 'inner_fold': inner, 'n_validation': len(pred)}))


if __name__ == '__main__':
    main()

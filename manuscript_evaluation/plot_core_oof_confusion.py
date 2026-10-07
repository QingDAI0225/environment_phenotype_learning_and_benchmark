#!/usr/bin/env python3
"""Plot accepted 2,000-read six-fold OOF confusion matrices.

Cells show pooled held-out BioSample counts across six folds; each true-class
row sums to 30. LDA cells average the nine protocol model matrices.
Macro F1 for each single model is calculated from the displayed matrix.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ANALYSES = ROOT / 'embedding_results/method_benchmark_data_20260503/analyses'
CLASSES = ('Freshwater', 'Gut', 'Marine', 'Soil', 'Wastewater')
SHORT = ('F', 'G', 'M', 'S', 'W')


def tsv(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


def predictions(paths, sample='sample_id', fold='outer_fold', truth='true_label',
                predicted='predicted_label', policy=None, depth=None, replicate=None):
    result = {}
    for path in paths:
        for row in tsv(path):
            if policy is not None and row['policy'] != policy:
                continue
            if depth is not None and int(row['depth']) != depth:
                continue
            if replicate is not None and int(row['replicate']) != replicate:
                continue
            key = row[sample]
            if key in result:
                raise ValueError(f'Duplicate sample {key}: {path}')
            label = (row[predicted] if predicted in row else
                     CLASSES[int(np.argmax([float(row[f'prob_{c}']) for c in CLASSES]))])
            fold_value = row[fold] if fold in row else path.parent.name.rsplit('_', 1)[1]
            result[key] = (int(fold_value), row[truth], label)
    return result


def ten_seed_predictions(paths):
    grouped = defaultdict(dict)
    identities = {}
    for path in paths:
        for row in tsv(path):
            if (int(row['depth']), int(row['replicate'])) != (2000, 1):
                continue
            sample = row['sample_id']
            identity = (int(row['outer_fold']), row['true_label'])
            if sample in identities and identities[sample] != identity:
                raise ValueError(f'Inconsistent identity for {sample}')
            identities[sample] = identity
            seed = int(row['seed_index'])
            if seed in grouped[sample]:
                raise ValueError(f'Duplicate seed {seed} for {sample}')
            grouped[sample][seed] = np.array([float(row[f'prob_{c}']) for c in CLASSES])
    result = {}
    for sample, by_seed in grouped.items():
        if set(by_seed) != set(range(1, 11)):
            raise ValueError(f'Incomplete ten-seed ensemble for {sample}')
        mean_prob = np.mean([by_seed[i] for i in range(1, 11)], axis=0)
        result[sample] = (*identities[sample], CLASSES[int(mean_prob.argmax())])
    return result


def confusion(values, reference=None):
    if len(values) != 150:
        raise ValueError(f'Expected 150 OOF samples, found {len(values)}')
    if Counter(fold for fold, _, _ in values.values()) != {i: 25 for i in range(1, 7)}:
        raise ValueError('Expected 25 samples in each of six held-out folds')
    identity = {sample: row[:2] for sample, row in values.items()}
    if reference is not None and identity != reference:
        raise ValueError('OOF sample, fold, or true-label mismatch')
    matrix = np.zeros((5, 5), dtype=int)
    for _, truth, predicted in values.values():
        matrix[CLASSES.index(truth), CLASSES.index(predicted)] += 1
    if not np.array_equal(matrix.sum(axis=1), np.full(5, 30)):
        raise ValueError('Expected 30 samples per environment')
    return matrix, identity


def macro_f1(matrix):
    denominators = matrix.sum(axis=0) + matrix.sum(axis=1)
    return float(np.mean(np.divide(2 * np.diag(matrix), denominators,
                                   out=np.zeros(5, dtype=float), where=denominators != 0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analyses-root', type=Path, default=ANALYSES)
    parser.add_argument('--output-prefix', type=Path,
                        default=ROOT / 'manuscript/figures/core_oof_confusion_matrices_current')
    args = parser.parse_args()
    a = args.analyses_root
    tax = a / 'taxonomy_pinned_kraken_reproduction_v1/performance'
    xgb_current = a / 'final_test_time_saturation_v1/xgb'
    seed10 = a / 'environment_attention_optuna_expanded56_v2/embedding_seed10_saturation/saturation_units'
    panels = [
        ('Family XGBoost', predictions(sorted(xgb_current.glob('outer_fold_*/predictions.tsv')),
                                       depth=2000, replicate=1)),
        ('Species elastic net', predictions([tax / 'elastic_net_species_oof_predictions.tsv'],
                                            sample='biosample_accession', fold='fold')),
        ('Genus ABMIL (3 seeds)', predictions(sorted((a / 'taxonomy_pinned_kraken_reproduction_v1/abmil/genus').glob('outer_fold_*/outer_ensemble_predictions.tsv')))),
        ('Evo2 ABMIL (3 seeds)', predictions([a / 'abmil_reconstructed_index_parity_v1/summary_2000/oof_ensemble_predictions.tsv'], depth=2000, replicate=1)),
        ('Evo2 ABMIL (10 seeds)', ten_seed_predictions(sorted(seed10.glob('outer_fold_*/predictions.tsv')))),
        ('Evo2 anchor allocation', predictions([a / 'gmm_anchor_deterministic_v1/results/unsupervised/outer_predictions.tsv'])),
        ('Evo2 K-means + XGBoost', predictions([a / 'kmeans_xgb_reproduction_v1/results/predictions.tsv'],
                                               sample='biosample_accession')),
    ]
    fusion = a / 'final_fusion_2000_v1/genus/xgb'
    fusion_paths = sorted(fusion.glob('outer_fold_*/outer_predictions.tsv'))
    if len(fusion_paths) == 6 and all((p.parent / 'COMPLETE.json').is_file() for p in fusion_paths):
        for policy, name in (('feature', 'XGBoost feature fusion'),
                             ('probability', 'XGBoost probability fusion')):
            panels.append((name, predictions(fusion_paths, fold='fold', policy=policy)))
    abmil_fusion = a / 'final_fusion_2000_v1/genus/abmil'
    abmil_paths = sorted(abmil_fusion.glob('outer_fold_*/outer_predictions.tsv'))
    if len(abmil_paths) == 6 and all((p.parent / 'COMPLETE.json').is_file() for p in abmil_paths):
        for policy, name in (('feature', 'ABMIL feature fusion'),
                             ('probability', 'ABMIL probability fusion')):
            panels.append((name, predictions(abmil_paths, policy=policy)))
    reference = None
    matrices = []
    for name, values in panels:
        matrix, identity = confusion(values, reference)
        if reference is None:
            reference = identity
        matrices.append((name, matrix))

    lda_paths = sorted((a / 'kmeans_lda_reproduction_v1/replications').glob('codebook_*_lda_*/outer_predictions.tsv'))
    if len(lda_paths) != 9:
        raise ValueError(f'Expected nine protocol LDA models, found {len(lda_paths)}')
    lda_matrices = []
    for path in lda_paths:
        values = predictions([path], sample='biosample_accession', truth='environment',
                             predicted='predicted_environment')
        matrix, _ = confusion(values, reference)
        lda_matrices.append(matrix)
    lda_model_mean_f1 = float(np.mean([macro_f1(m) for m in lda_matrices]))
    if abs(lda_model_mean_f1 - 0.7233450464345516) > 1e-10:
        raise ValueError(f'LDA main-table F1 mismatch: {lda_model_mean_f1}')
    matrices.append(('Evo2 K-means + LDA', np.mean(lda_matrices, axis=0)))

    expected = {
        'Family XGBoost': float(next(row['macro_f1'] for row in
                                   tsv(ROOT / 'manuscript/tables/core_main_table_current.tsv')
                                   if row['method'] == 'Taxonomy family + XGBoost')),
        'Species elastic net': 0.973319,
        'Genus ABMIL (3 seeds)': float(next(row['macro_f1'] for row in
                                         tsv(ROOT / 'manuscript/tables/core_main_table_current.tsv')
                                         if row['method'] == 'Taxonomy genus + ABMIL')),
        'Evo2 ABMIL (3 seeds)': 0.9269194564879968,
        'Evo2 ABMIL (10 seeds)': 0.9669398398211957,
        'Evo2 anchor allocation': 0.9263650758,
        'Evo2 K-means + XGBoost': 0.7372238176481185,
    }
    for name, matrix in matrices:
        if name in expected and abs(macro_f1(matrix) - expected[name]) > 1e-5:
            raise ValueError(f'Main-table macro F1 mismatch: {name}: {macro_f1(matrix)} vs {expected[name]}')
    fusion_table = a / 'final_fusion_2000_v1/genus/main_table_fusion_2000.tsv'
    fusion_complete = a / 'final_fusion_2000_v1/genus/MAIN_TABLE_FUSION_COMPLETE.json'
    if fusion_complete.is_file():
        if not fusion_table.is_file():
            raise ValueError('Fusion completion exists without the main table')
        names = {('xgb', 'feature'): 'XGBoost feature fusion',
                 ('xgb', 'probability'): 'XGBoost probability fusion',
                 ('abmil', 'feature'): 'ABMIL feature fusion',
                 ('abmil', 'probability'): 'ABMIL probability fusion'}
        matrix_f1 = {name: macro_f1(matrix) for name, matrix in matrices}
        for row in tsv(fusion_table):
            name = names[(row['model'], row['fusion'])]
            if name not in matrix_f1 or abs(matrix_f1[name] - float(row['macro_f1'])) > 1e-10:
                raise ValueError(f'Fusion matrix/main-table macro F1 mismatch: {name}')

    for name, matrix in matrices:
        if not np.allclose(matrix.sum(axis=1), 30):
            raise ValueError(f'Each true-class row must sum to 30: {name}')

    out = args.output_prefix
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix('.tsv').open('w', newline='') as handle:
        writer = csv.writer(handle, delimiter='\t')
        writer.writerow(('method', 'true_environment', 'predicted_environment',
                         'equivalent_biosamples', 'row_proportion', 'f1_from_matrix', 'main_table_f1'))
        for name, matrix in matrices:
            for i, truth in enumerate(CLASSES):
                for j, predicted in enumerate(CLASSES):
                    writer.writerow((name, truth, predicted, f'{matrix[i, j]:.12g}',
                                     matrix[i, j] / 30, macro_f1(matrix),
                                     lda_model_mean_f1 if name == 'Evo2 K-means + LDA' else macro_f1(matrix)))
    n_cols = 5 if len(matrices) > 12 else 4
    n_rows = int(np.ceil(len(matrices) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4.05 * n_rows), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.035, h_pad=0.035, wspace=0.04, hspace=0.08)
    for ax, (name, matrix) in zip(axes.flat, matrices):
        ax.imshow(matrix / 30, cmap='Blues', vmin=0, vmax=1, interpolation='nearest')
        label = (f'mean F1 {lda_model_mean_f1:.4f}; matrix F1 {macro_f1(matrix):.4f}'
                 if name == 'Evo2 K-means + LDA' else f'macro F1 = {macro_f1(matrix):.4f}')
        ax.set_title(f'{name}\n{label}', fontsize=11, pad=8)
        ax.set_xticks(range(5), SHORT, fontsize=9)
        ax.set_yticks(range(5), SHORT, fontsize=9)
        ax.set_xlabel('Predicted', fontsize=9)
        ax.set_ylabel('True', fontsize=9)
        for i in range(5):
            for j in range(5):
                cell_text = (f'{matrix[i, j]:.2f}'.rstrip('0').rstrip('.')
                             if name == 'Evo2 K-means + LDA' else str(int(matrix[i, j])))
                ax.text(j, i, cell_text, ha='center', va='center', fontsize=10,
                        color='white' if matrix[i, j] >= 17 else '#243449')
        ax.tick_params(length=0)
        ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
        ax.grid(which='minor', color='white', linewidth=1)
        ax.tick_params(which='minor', bottom=False, left=False)
    for ax in axes.flat[len(matrices):]:
        ax.axis('off')
    fig.suptitle('Six-fold held-out confusion matrices (2,000 reads; each true-class row = 30 BioSamples)', fontsize=14)
    for suffix in ('.png', '.pdf'):
        fig.savefig(out.with_suffix(suffix), dpi=220, facecolor='white')
    plt.close(fig)
    audit = {'definition': 'Six-fold pooled OOF counts, 30 BioSamples per true class; LDA averages nine protocol model matrices',
             'models': {name: macro_f1(matrix) for name, matrix in matrices},
             'lda_mean_model_f1': lda_model_mean_f1,
             'fusion_main_table_checked': fusion_complete.is_file()}
    out.with_suffix('.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()

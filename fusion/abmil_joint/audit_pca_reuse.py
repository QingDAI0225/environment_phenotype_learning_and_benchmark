#!/usr/bin/env python3
"""Hash and split-audit label-free historical PCA caches before fusion reuse."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import load_samples, resolve_splits, sha256_file, verify_completion


def main() -> None:
    parser = argparse.ArgumentParser()
    for option in ('metadata', 'reports_dir', 'packed_dir', 'pca_cache_dir', 'output'):
        parser.add_argument('--' + option.replace('_', '-'), type=Path, required=True)
    args = parser.parse_args()
    samples, _ = load_samples(args.metadata, args.reports_dir, args.packed_dir)
    identities = {}
    for outer in range(1, 7):
        outer_train, outer_test, inner_splits, _ = resolve_splits(samples, outer)
        for inner in range(1, 7):
            if inner <= 5:
                train, _ = inner_splits[inner - 1]
                transformed = outer_train
                name = f'inner_{inner:02d}'
            else:
                train = outer_train
                transformed = outer_train + outer_test
                name = 'outer_refit'
            cache = args.pca_cache_dir / f'outer_fold_{outer:02d}' / name
            complete = verify_completion(cache, full_hash=True)
            identity = complete['identity']
            if identity['fit_sample_ids'] != [row['biosample_accession'] for row in train]:
                raise RuntimeError(f'PCA fit samples disagree: {cache}')
            if identity['transform_sample_ids'] != [row['biosample_accession'] for row in transformed]:
                raise RuntimeError(f'PCA transform samples disagree: {cache}')
            if identity['fit_read_cap'] != 50000 or identity['pca_dim'] != 2048:
                raise RuntimeError(f'PCA preprocessing differs: {cache}')
            identities[str(cache)] = sha256_file(cache / 'COMPLETE.json')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {'schema': 1, 'n_caches': len(identities),
               'packed_complete_sha256': sha256_file(args.packed_dir / 'COMPLETE.json'),
               'cache_complete_sha256': identities}
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    print(f'[OK] SHA-verified {len(identities)} cache units')


if __name__ == '__main__':
    main()

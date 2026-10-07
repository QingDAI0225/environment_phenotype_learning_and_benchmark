#!/usr/bin/env python3
"""Require a regenerated SRA-derived forward FASTA to equal the AWS benchmark FASTA."""
import hashlib
import json
import sys
from pathlib import Path


def records(path):
    name = None
    seq = []
    with Path(path).open() as handle:
        for line in handle:
            line = line.strip()
            if line.startswith('>'):
                if name is not None:
                    yield name, ''.join(seq)
                name, seq = line[1:].split()[0], []
            elif name is None:
                raise ValueError('Sequence before FASTA header')
            else:
                seq.append(line)
    if name is not None:
        yield name, ''.join(seq)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    generated, archived, destination = map(Path, sys.argv[1:4])
    regenerated = [(h, s) for h, s in records(generated) if h.endswith('|shift0')]
    reference = list(records(archived))
    if len(regenerated) != 2000 or regenerated != reference:
        raise RuntimeError(f'SRA regeneration differs from archived benchmark FASTA: {len(regenerated)} vs {len(reference)}')
    report = {'run_accession': regenerated[0][0].split('|')[0], 'matched_records': 2000,
              'generated_fasta_sha256': sha(generated), 'archived_fasta_sha256': sha(archived),
              'sequences_and_order_exact': True}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps(report, sort_keys=True))


if __name__ == '__main__':
    main()

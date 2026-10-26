"""Canonical reverse-complement-collapsed tetranucleotide frequencies."""
import numpy as np
DNA = 'ACGT'
REV = str.maketrans('ACGT', 'TGCA')
KMERS = [a+b+c+d for a in DNA for b in DNA for c in DNA for d in DNA]
CANON = sorted({min(k, k.translate(REV)[::-1]) for k in KMERS})
KINDEX = {k: CANON.index(min(k, k.translate(REV)[::-1])) for k in KMERS}

def tnf(seq: str) -> np.ndarray:
    counts = np.zeros(len(CANON), dtype=np.float32)
    for i in range(len(seq) - 3):
        k = seq[i:i+4]
        idx = KINDEX.get(k)
        if idx is not None:
            counts[idx] += 1
    total = counts.sum()
    if total == 0:
        raise RuntimeError('Read has zero canonical 4-mers')
    return counts / total

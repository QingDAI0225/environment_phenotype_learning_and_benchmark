#!/usr/bin/env python3
"""Check that every accepted FASTQ exists and has a valid complete gzip stream."""
import csv
import gzip
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = Path(__file__).resolve().parent
SOURCE = BASE / 'data/screen_20261005/final_confirmed_samples.tsv'
ROOT = BASE / 'downloads'
SIZE_MANIFEST = ROOT / 'remote_size_manifest.tsv'


def check(row):
    path = ROOT / row['panel'] / row['environment'] / row['bioproject'] / row['biosample'] / (row['run'] + '.fastq.gz')
    status = 'ok'
    error = ''
    size = path.stat().st_size if path.exists() else 0
    if not path.exists():
        status, error = 'missing', 'file not present'
    else:
        try:
            with gzip.open(path, 'rb') as handle:
                while handle.read(8 * 1024 * 1024):
                    pass
        except Exception as exc:
            status, error = 'invalid_gzip', str(exc)
    return {'panel': row['panel'], 'environment': row['environment'],
            'bioproject': row['bioproject'], 'biosample': row['biosample'],
            'run': row['run'], 'path': str(path), 'bytes': size,
            'status': status, 'error': error}


with SOURCE.open(newline='') as handle:
    rows = list(csv.DictReader(handle, delimiter='\t'))
with SIZE_MANIFEST.open(newline='') as handle:
    expected = {row['run']: int(row['fastq_bytes'])
                for row in csv.DictReader(handle, delimiter='\t')}
assert len(rows) == len(expected) == 305
missing_or_wrong = []
for row in rows:
    path = ROOT / row['panel'] / row['environment'] / row['bioproject'] / row['biosample'] / (row['run'] + '.fastq.gz')
    if not path.is_file() or path.stat().st_size != expected[row['run']]:
        missing_or_wrong.append(row['run'])
if missing_or_wrong:
    print(f'Download incomplete or wrong size for {len(missing_or_wrong)} runs: {missing_or_wrong}')
    raise SystemExit(1)

# Refresh timestamps after all FASTQ files pass byte-size verification.
touched_at = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
for row in rows:
    path = ROOT / row['panel'] / row['environment'] / row['bioproject'] / row['biosample'] / (row['run'] + '.fastq.gz')
    path.touch()
(ROOT / 'touch_complete.txt').write_text(
    f'{touched_at}\t305 FASTQ files touched after complete byte-size verification\n')
print(f'Touched all 305 complete FASTQ files at {touched_at}', flush=True)

with ThreadPoolExecutor(max_workers=2) as executor:
    checked = [future.result() for future in as_completed(executor.submit(check, row) for row in rows)]
checked.sort(key=lambda row: (row['panel'], row['environment'], row['bioproject'], row['biosample']))
with (ROOT / 'verification.tsv').open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(checked[0]), delimiter='\t')
    writer.writeheader()
    writer.writerows(checked)
passed = sum(row['status'] == 'ok' for row in checked)
print(f'{passed}/{len(checked)} complete gzip files')
if passed != len(checked):
    raise SystemExit(1)

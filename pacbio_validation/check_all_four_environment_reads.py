#!/usr/bin/env python3
"""Verify >=2,000 public FASTQ reads >=4 kb for retained panel candidates.

The audit is append-only while running, so interrupted runs can resume.
Each candidate has one representative run per BioSample.
"""
import csv
import gzip
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent / 'data'
SCREEN = ROOT / 'screen_20261005'
OUT = SCREEN / 'all_four_environment_read_audit.tsv'
FIELDS = ['panel', 'environment', 'bioproject', 'biosample', 'run',
          'url', 'tested_reads', 'qualifying_reads', 'first_header',
          'result', 'error']


def read(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


rows = [r for panel in ('canonical', 'challenging')
        for r in read(SCREEN / f'post_screen_{panel}_remaining.tsv')
        if panel == 'challenging' or r['environment'] != 'freshwater']
assert len(rows) == len({r['run'] for r in rows})
ena = {r['run_accession']: r for path in (ROOT / 'ena_files_20261005').glob('*.tsv')
       for r in read(path)}
done = {r['run'] for r in read(OUT)} if OUT.exists() else set()


def inspect(row):
    run = row['run']
    path = ena.get(run, {}).get('fastq_ftp', '').split(';')[0]
    item = {k: row[k] for k in ('panel', 'environment', 'bioproject', 'biosample', 'run')}
    item.update(url='https://' + path if path else '', tested_reads=0,
                qualifying_reads=0, first_header='', result='no_fastq_url', error='')
    if not path:
        return item
    try:
        with requests.get(item['url'], stream=True, timeout=(15, 45)) as response:
            response.raise_for_status()
            response.raw.decode_content = False
            with gzip.GzipFile(fileobj=response.raw) as fastq:
                while item['tested_reads'] < 100000 and item['qualifying_reads'] < 2000:
                    header = fastq.readline()
                    if not header:
                        break
                    seq = fastq.readline().rstrip(b'\r\n')
                    plus = fastq.readline()
                    qual = fastq.readline().rstrip(b'\r\n')
                    if not header.startswith(b'@') or not plus.startswith(b'+') or len(seq) != len(qual):
                        raise ValueError('malformed FASTQ')
                    if not item['first_header']:
                        item['first_header'] = header.decode('utf-8', 'replace').strip()[:200]
                    item['tested_reads'] += 1
                    item['qualifying_reads'] += len(seq) >= 4000
                item['result'] = ('passes_read_count_and_length' if item['qualifying_reads'] >= 2000
                                  else 'inconclusive_prefix_cap' if item['tested_reads'] >= 100000
                                  else 'fails_complete_fastq')
    except Exception as exc:
        item['result'] = 'transfer_or_parse_error'
        item['error'] = f'{type(exc).__name__}: {exc}'[:300]
    return item


pending = [r for r in rows if r['run'] not in done]
with OUT.open('a', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter='\t')
    if not done:
        writer.writeheader()
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(inspect, row) for row in pending]
        for number, future in enumerate(as_completed(futures), 1):
            item = future.result()
            writer.writerow(item)
            handle.flush()
            if number % 20 == 0 or item['result'] != 'passes_read_count_and_length':
                print(number, '/', len(pending), item['run'], item['result'],
                      item['tested_reads'], item['qualifying_reads'], flush=True)
print('complete', len(read(OUT)), '/', len(rows), flush=True)

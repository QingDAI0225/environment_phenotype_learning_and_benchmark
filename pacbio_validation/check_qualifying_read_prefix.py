#!/usr/bin/env python3
"""Stream public ENA FASTQ until 2,000 reads of >=4,000 nt are observed.

The result proves the threshold when it passes; a capped prefix cannot prove a
run has fewer than 2,000 qualifying reads. The requested URL is recorded.
"""
import csv
import gzip
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'data'
SCREEN = ROOT / 'screen_20261005'


def tsv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


rows = [r for panel in ('canonical', 'challenging')
        for r in tsv(SCREEN / f'post_screen_{panel}_remaining.tsv')
        if (r['panel'], r['environment']) in
        (('canonical', 'soil'), ('challenging', 'wastewater'))]
ena = {r['run_accession']: r for path in (ROOT / 'ena_files_20261005').glob('*.tsv')
       for r in tsv(path)}


def check(row):
    run = row['run']
    item = ena.get(run, {})
    path = item.get('fastq_ftp', '').split(';')[0]
    result = {k: row[k] for k in ('panel', 'environment', 'bioproject', 'biosample', 'run')}
    result.update(url='https://' + path if path else '', tested_reads=0,
                  qualifying_reads=0, first_header='', result='no_fastq_url', error='')
    if not path:
        return result
    try:
        with requests.get(result['url'], stream=True, timeout=(15, 45)) as resp:
            resp.raise_for_status()
            resp.raw.decode_content = False
            with gzip.GzipFile(fileobj=resp.raw) as fastq:
                while result['tested_reads'] < 100000 and result['qualifying_reads'] < 2000:
                    header = fastq.readline()
                    if not header:
                        break
                    sequence = fastq.readline().rstrip(b'\r\n')
                    plus = fastq.readline()
                    quality = fastq.readline().rstrip(b'\r\n')
                    if not header.startswith(b'@') or not plus.startswith(b'+') or len(sequence) != len(quality):
                        raise ValueError('malformed FASTQ record')
                    if not result['first_header']:
                        result['first_header'] = header.decode('utf-8', 'replace').strip()[:200]
                    result['tested_reads'] += 1
                    result['qualifying_reads'] += len(sequence) >= 4000
                if result['qualifying_reads'] >= 2000:
                    result['result'] = 'passes_read_count_and_length'
                elif result['tested_reads'] >= 100000:
                    result['result'] = 'inconclusive_prefix_cap'
                else:
                    result['result'] = 'fails_complete_fastq'
    except Exception as exc:
        result['result'] = 'transfer_or_parse_error'
        result['error'] = f'{type(exc).__name__}: {exc}'[:300]
    return result


out = []
with ThreadPoolExecutor(max_workers=4) as pool:
    futures = [pool.submit(check, r) for r in rows]
    for future in as_completed(futures):
        result = future.result()
        out.append(result)
        print(result['run'], result['result'], result['tested_reads'],
              result['qualifying_reads'], flush=True)
out.sort(key=lambda r: (r['panel'], r['environment'], r['bioproject'], r['biosample']))
with (SCREEN / 'read_prefix_audit.tsv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(out[0]), delimiter='\t')
    writer.writeheader()
    writer.writerows(out)

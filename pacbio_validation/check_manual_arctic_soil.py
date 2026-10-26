#!/usr/bin/env python3
"""Verify the hand-curated Arctic soil run against public ENA FASTQ reads."""
import csv
import gzip
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent / 'data'
SCREEN = ROOT / 'screen_20261005'
with (ROOT / 'ena_files_20261005' / 'PRJNA1456484.tsv').open(newline='') as f:
    ena = next(r for r in csv.DictReader(f, delimiter='\t')
               if r['run_accession'] == 'SRR38223762')
with (SCREEN / 'file_identity_audit.tsv').open(newline='') as f:
    identity = next(r for r in csv.DictReader(f, delimiter='\t')
                    if r['run'] == 'SRR38223762')
url = 'https://' + ena['fastq_ftp'].split(';')[0]
tested = qualifying = 0
first_header = ''
with requests.get(url, stream=True, timeout=(15, 60)) as response:
    response.raise_for_status()
    response.raw.decode_content = False
    with gzip.GzipFile(fileobj=response.raw) as fastq:
        while qualifying < 2000 and tested < 100000:
            header = fastq.readline()
            if not header:
                break
            sequence = fastq.readline().rstrip(b'\r\n')
            plus = fastq.readline()
            quality = fastq.readline().rstrip(b'\r\n')
            assert header.startswith(b'@') and plus.startswith(b'+')
            assert len(sequence) == len(quality)
            first_header = first_header or header.decode('utf-8', 'replace').strip()
            tested += 1
            qualifying += len(sequence) >= 4000
result = {'bioproject': 'PRJNA1456484', 'biosample': 'SAMN57408499',
          'run': 'SRR38223762', 'original_filename': identity['ncbi_original_files'],
          'fastq_url': url, 'first_header': first_header, 'tested_reads': tested,
          'qualifying_reads': qualifying,
          'result': 'passes_read_count_and_length' if qualifying >= 2000 else 'inconclusive'}
with (SCREEN / 'manual_arctic_read_audit.tsv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(result), delimiter='\t')
    writer.writeheader()
    writer.writerow(result)
print(result['run'], result['result'], tested, qualifying)

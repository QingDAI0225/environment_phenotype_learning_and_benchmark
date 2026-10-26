#!/usr/bin/env python3
"""Retrieve ENA run file metadata for every candidate BioProject.

This is metadata only; no sequence files are downloaded. Each project
response is archived verbatim for later replay and audit.
"""

import argparse
import csv
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import requests

URL = 'https://www.ebi.ac.uk/ena/portal/api/filereport'
FIELDS = 'run_accession,study_accession,fastq_ftp,submitted_ftp,submitted_format,submitted_file_role,bam_ftp,read_count,base_count'


def fetch(project, out):
    path = out / f'{project}.tsv'
    if path.exists():
        return project, path
    for attempt in range(5):
        try:
            response = requests.get(URL, params={
                'accession': project, 'result': 'read_run',
                'fields': FIELDS, 'format': 'tsv',
            }, timeout=45, headers={'User-Agent': 'pacbio-validation-metadata-audit/1.0'})
            response.raise_for_status()
            if not response.text.startswith('run_accession\t'):
                raise ValueError(f'Unexpected ENA response for {project}: {response.text[:200]}')
            path.write_text(response.text)
            return project, path
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidates', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    projects = sorted({r['bioproject'] for panel in ('canonical', 'challenging')
                       for r in csv.DictReader((args.candidates / f'{panel}_candidates.tsv').open(), delimiter='\t')})
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(fetch, p, args.output) for p in projects]
        for index, future in enumerate(as_completed(futures), 1):
            project, path = future.result()
            if index % 20 == 0 or index == len(futures):
                print(f'{index}/{len(futures)} projects; last {project}', flush=True)
    (args.output / 'retrieval.txt').write_text(
        f'endpoint={URL}\nfields={FIELDS}\nretrieved_utc={datetime.now(timezone.utc).isoformat()}\n'
    )


if __name__ == '__main__':
    main()

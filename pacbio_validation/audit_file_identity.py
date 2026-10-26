#!/usr/bin/env python3
"""Join candidate runs to archived NCBI original filenames and ENA submissions."""

import argparse
import csv
import gzip
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


def basenames(paths):
    return ';'.join(x.rsplit('/', 1)[-1] for x in paths.split(';') if x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidates', required=True, type=Path)
    parser.add_argument('--snapshots', required=True, nargs='+', type=Path)
    parser.add_argument('--ena-reports', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    candidate_rows = [r for panel in ('canonical', 'challenging') for r in csv.DictReader(
        (args.candidates / f'{panel}_candidates.tsv').open(), delimiter='\t')]
    wanted = {r['run'] for r in candidate_rows}
    run_info = {}
    for snapshot in args.snapshots:
        for path in sorted(snapshot.glob('sra_xml_*.xml.gz')):
            with gzip.open(path, 'rb') as handle:
                root = ET.fromstring(handle.read())
            for package in root.findall('EXPERIMENT_PACKAGE'):
                for run in package.findall('RUN_SET/RUN'):
                    accession = run.get('accession', '')
                    if accession not in wanted:
                        continue
                    original_files = [f.get('filename', '') for f in run.findall('SRAFiles/SRAFile')
                                      if f.get('supertype') == 'Original']
                    run_info[accession] = {
                        'ncbi_run_alias': run.get('alias', ''),
                        'ncbi_original_files': ';'.join(original_files),
                    }
    ena_info = {}
    for path in sorted(args.ena_reports.glob('*.tsv')):
        with path.open() as handle:
            for row in csv.DictReader(handle, delimiter='\t'):
                if row['run_accession'] in wanted:
                    ena_info[row['run_accession']] = row
    rows = []
    for r in candidate_rows:
        accession = r['run']
        ncbi = run_info.get(accession, {})
        ena = ena_info.get(accession, {})
        submitted = basenames(ena.get('submitted_ftp', ''))
        original = ncbi.get('ncbi_original_files', '')
        evidence = ' '.join([original, submitted]).lower()
        if re.search(r'hifi|ccs|circular.consensus', evidence):
            identity = 'filename_hifi_or_ccs'
        elif re.search(r'subreads?', evidence):
            identity = 'original_filename_subreads'
        else:
            identity = 'filename_ambiguous'
        rows.append({
            'panel': r['panel'], 'environment': r['environment'],
            'bioproject': r['bioproject'], 'biosample': r['biosample'],
            'run': accession, 'model': r['model'],
            'ncbi_run_alias': ncbi.get('ncbi_run_alias', ''),
            'ncbi_original_files': original,
            'ena_submitted_files': submitted,
            'ena_generated_fastq': basenames(ena.get('fastq_ftp', '')),
            'file_identity_evidence': identity,
            'sra_study_title': r['study_title'],
        })
    if len(run_info) != len(wanted):
        raise ValueError(f'NCBI XML covers {len(run_info)}/{len(wanted)} candidate runs')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader(); writer.writerows(rows)
    for key in [('canonical', 'soil'), ('challenging', 'marine')]:
        print(key, Counter(r['file_identity_evidence'] for r in rows if (r['panel'], r['environment']) == key))


if __name__ == '__main__':
    main()

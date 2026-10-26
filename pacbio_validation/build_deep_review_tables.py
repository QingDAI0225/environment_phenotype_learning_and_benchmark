#!/usr/bin/env python3
"""Join literature/source decisions to measured FASTQ read-prefix results."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'data' / 'screen_20261005'


def read(path):
    with (ROOT / path).open(newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def write(path, rows):
    with (ROOT / path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


projects = {(r['panel'], r['environment'], r['bioproject']): r
            for r in read('deep_review_project_evidence.tsv')}
reads = {r['run']: r for r in read('read_prefix_audit.tsv')}
samples = []
for panel, environment in (('canonical', 'soil'), ('challenging', 'wastewater')):
    for row in read(f'post_screen_{panel}_remaining.tsv'):
        if row['environment'] != environment:
            continue
        project = projects[(panel, environment, row['bioproject'])]
        read_check = reads[row['run']]
        assert read_check['result'] == 'passes_read_count_and_length', row['run']
        samples.append({
            'panel': panel, 'environment': environment,
            'bioproject': row['bioproject'], 'biosample': row['biosample'],
            'run': row['run'], 'decision': project['decision'],
            'qualifying_reads_observed': read_check['qualifying_reads'],
            'reads_examined': read_check['tested_reads'],
            'paper_status': project['paper_status'],
            'paper_url': project['paper_url'],
            'evidence_note': project['evidence_note'],
            'fastq_url': read_check['url'],
        })
assert len(samples) == 34 and len(projects) == 22
write('deep_review_samples.tsv', samples)
write('deep_review_accepted.tsv', [r for r in samples if r['decision'] == 'accept'])
write('deep_review_unresolved.tsv', [r for r in samples if r['decision'] == 'unresolved'])
summary = []
for panel, environment in (('canonical', 'soil'), ('challenging', 'wastewater')):
    subset = [r for r in samples if (r['panel'], r['environment']) == (panel, environment)]
    for decision in ('accept', 'unresolved', 'exclude'):
        group = [r for r in subset if r['decision'] == decision]
        summary.append({'panel': panel, 'environment': environment,
                        'decision': decision, 'biosamples': len({r['biosample'] for r in group}),
                        'bioprojects': len({r['bioproject'] for r in group})})
write('deep_review_summary.tsv', summary)
for row in summary:
    print('\t'.join(str(v) for v in row.values()))

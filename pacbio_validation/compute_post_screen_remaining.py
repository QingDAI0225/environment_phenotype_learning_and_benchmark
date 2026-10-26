#!/usr/bin/env python3
"""Apply documented specimen/file review to the frozen candidate snapshot."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'data' / 'screen_20261005'


def read(name):
    with (ROOT / name).open(newline='') as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


def write(name, rows, fields):
    with (ROOT / name).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter='\t', extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


weak = {(r['panel'], r['environment'], r['bioproject']): r
        for r in read('weak_group_project_review.tsv')}
extra = read('additional_metadata_exclusions.tsv')
files = {(r['panel'], r['environment'], r['run']): r
         for r in read('file_identity_audit.tsv')}
all_rows = read('canonical_candidates.tsv') + read('challenging_candidates.tsv')
assert len(all_rows) == len(files), 'File audit must cover every candidate run'

reviewed = []
for row in all_rows:
    key = (row['panel'], row['environment'], row['bioproject'])
    reasons = []
    decision = weak.get(key, {}).get('metadata_decision', 'needs_review')
    if decision == 'exclude':
        reasons.append(weak[key]['reason'])
    file_evidence = files[row['panel'], row['environment'], row['run']]['file_identity_evidence']
    if file_evidence == 'original_filename_subreads':
        reasons.append('original submitted file explicitly names polymerase subreads')
    reasons += [e['reason'] for e in extra
                if e['panel'] == row['panel'] and e['environment'] == row['environment']
                and e['bioproject'] == row['bioproject']
                and (not e['biosample'] or e['biosample'] == row['biosample'])]
    if reasons:
        decision = 'exclude'
    row = dict(row)
    row['post_screen_decision'] = decision
    row['post_screen_reason'] = '; '.join(dict.fromkeys(reasons))
    row['file_identity_evidence'] = file_evidence
    reviewed.append(row)

write('post_screen_all_decisions.tsv', reviewed, list(reviewed[0]))
summary = []
for panel in ('canonical', 'challenging'):
    kept = [r for r in reviewed if r['panel'] == panel and r['post_screen_decision'] != 'exclude']
    write(f'post_screen_{panel}_remaining.tsv', kept, list(kept[0]))
    for env in ('gut', 'marine', 'soil', 'wastewater'):
        rows = [r for r in kept if r['environment'] == env]
        summary.append({'panel': panel, 'environment': env,
                        'remaining_biosamples': len({r['biosample'] for r in rows}),
                        'remaining_bioprojects': len({r['bioproject'] for r in rows})})
write('post_screen_remaining_summary.tsv', summary, list(summary[0]))
for r in summary:
    print('\t'.join(str(v) for v in r.values()))

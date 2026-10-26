#!/usr/bin/env python3
"""Compare the original hand-curated register with the NCBI candidate snapshot."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'data'
SCREEN = ROOT / 'screen_20261005'


def read(path, comments=False):
    with path.open(newline='') as f:
        lines = (line for line in f if not comments or not line.startswith('#'))
        return list(csv.DictReader(lines, delimiter='\t'))


old = read(ROOT / 'pacbio_external_candidates_50.tsv', comments=True)
new = read(SCREEN / 'canonical_candidates.tsv') + read(SCREEN / 'challenging_candidates.tsv')
by_sample = {r['biosample']: r for r in new}
assert len(old) == 50
out = []
for row in old:
    old_panel = 'challenging' if row['panel'] == 'label_challenging' else row['panel']
    newer = by_sample.get(row['biosample'])
    if row['biosample'] == 'UNFILLED':
        status, reason = 'unfilled_manual_slot', 'No accession in manual register.'
    elif row['bioproject'] == 'PRJNA1368358':
        status = 'excluded_enriched_consortium'
        reason = ('Published study describes oil-soil-derived consortia enriched for '
                  '14 days; not a direct environmental-soil specimen. '
                  'https://doi.org/10.3390/applmicrobiol6010003')
    elif newer is None:
        status, reason = 'missing_needs_review', 'Manual BioSample absent from new queue.'
    elif (old_panel, row['label']) != (newer['panel'], newer['environment']):
        status = 'covered_reclassified'
        reason = {
            'PRJNA1456484': ('Arctic active-layer soil is direct HiFi metagenome, '
                              'but the frozen Arctic/permafrost boundary rule puts it '
                              'in challenging soil. Public FASTQ yielded 2,000 '
                              'reads >=4 kb among the first 2,070; original file '
                              'says HiFi and first read header says /ccs. SRA instrument '
                              'model RS II conflicts with study protocol Revio.'),
            'PRJEB41592': ('Fram Strait polar seawater is assigned to challenging '
                           'marine by the frozen polar boundary rule.'),
            'PRJEB48021': ('WWTP anaerobic digester sludge is assigned to challenging '
                           'wastewater by the digester boundary rule.'),
        }.get(row['bioproject'], 'Automated context classification moved this BioSample.')
    else:
        status, reason = 'covered_same_group', 'BioSample already in the new candidate queue.'
    out.append({'manual_panel': old_panel, 'manual_environment': row['label'],
                'bioproject': row['bioproject'], 'biosample': row['biosample'],
                'manual_run': row['run'], 'overlap_status': status,
                'new_panel': newer['panel'] if newer else '',
                'new_environment': newer['environment'] if newer else '',
                'new_representative_run': newer['run'] if newer else '',
                'reason': reason})
with (SCREEN / 'manual_register_overlap_audit.tsv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(out[0]), delimiter='\t')
    writer.writeheader()
    writer.writerows(out)
print(Counter(r['overlap_status'] for r in out))

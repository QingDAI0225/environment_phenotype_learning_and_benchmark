#!/usr/bin/env python3
"""Join strict SRA candidates with manually reviewed source-discordant rescues."""

import argparse
import csv
from collections import Counter
from pathlib import Path

ENVIRONMENTS = ['freshwater', 'gut', 'marine', 'soil', 'wastewater']
# Source is GENOMIC in SRA. BioSample/experiment text identifies source soil
# (PRJNA658179) or wastewater-treatment sludge (PRJNA1189308). Both remain
# provisional until shotgun identity and CCS/read lengths are confirmed.
RESCUE_PROJECTS = {'PRJNA658179', 'PRJNA1189308'}


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


def write(path, rows, fields):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--strict', required=True, type=Path)
    parser.add_argument('--rescue', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = []
    project_rows = []
    for panel in ('canonical', 'challenging'):
        strict = read(args.strict / f'{panel}_candidates.tsv')
        rescue = [r for r in read(args.rescue / f'{panel}_candidates.tsv')
                  if r['bioproject'] in RESCUE_PROJECTS]
        for r in strict:
            r['metadata_tier'] = 'PACBIO_SMRT+METAGENOMIC+WGS'
            r['library_source'] = 'METAGENOMIC'
        for r in rescue:
            r['metadata_tier'] = 'title_rescue_source_discordant'
            r['library_source'] = 'GENOMIC'
            r['screen_status'] = 'provisional_source_discordant_requires_shotgun_verification'
            r['review_flags'] = ';'.join(filter(None, [r['review_flags'], 'sra_source_genomic_verify_shotgun_metagenome']))
        rows = strict + rescue
        ids = [r['biosample'] for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f'Duplicate BioSamples in {panel}')
        rows.sort(key=lambda r: (ENVIRONMENTS.index(r['environment']), r['bioproject'], r['biosample']))
        fields = ['metadata_tier', 'library_source'] + list(strict[0])
        write(args.output / f'{panel}_candidates.tsv', rows, fields)
        for environment in ENVIRONMENTS:
            block = [r for r in rows if r['environment'] == environment]
            summary.append({
                'panel': panel, 'environment': environment,
                'biosamples': len(block),
                'bioprojects': len({r['bioproject'] for r in block}),
                'ccs_mentioned': sum(r['ccs_metadata'] == 'mentioned' for r in block),
                'source_discordant': sum(r['metadata_tier'] != 'PACBIO_SMRT+METAGENOMIC+WGS' for r in block),
            })
            for project in sorted({r['bioproject'] for r in block}):
                group = [r for r in block if r['bioproject'] == project]
                first = max(group, key=lambda r: (
                    r['ccs_metadata'] == 'mentioned', int(r['spots']), int(r['avg_length'])))
                project_rows.append({
                    'panel': panel, 'environment': environment,
                    'bioproject': project, 'biosamples': len(group),
                    'first_review_biosample': first['biosample'],
                    'first_review_run': first['run'],
                    'ccs_mentioned_biosamples': sum(r['ccs_metadata'] == 'mentioned' for r in group),
                    'source_discordant_biosamples': sum(r['metadata_tier'] != 'PACBIO_SMRT+METAGENOMIC+WGS' for r in group),
                })
    write(args.output / 'screen_summary.tsv', summary, list(summary[0]))
    write(args.output / 'project_review_queue.tsv', project_rows, list(project_rows[0]))
    print('Final candidate counts:')
    for item in summary:
        print(item)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Extract searchable sample context from cached NCBI SRA XML packages."""

import argparse
import csv
import gzip
import re
import xml.etree.ElementTree as ET
from pathlib import Path


def clean(value):
    return re.sub(r"\s+", " ", value or "").strip()


def get(element, path):
    return clean(element.findtext(path))


def external_id(element, namespace):
    for item in element.findall('.//EXTERNAL_ID'):
        if item.get('namespace') == namespace:
            return clean(item.text)
    return ''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--snapshot', required=True, type=Path)
    args = parser.parse_args()
    paths = sorted(args.snapshot.glob('sra_xml_*.xml.gz'))
    if not paths:
        raise SystemExit('No cached SRA XML batches')
    rows = []
    for path in paths:
        with gzip.open(path, 'rb') as handle:
            root = ET.fromstring(handle.read())
        for package in root.findall('EXPERIMENT_PACKAGE'):
            experiment = package.find('EXPERIMENT')
            if experiment is None:
                continue
            sample = package.find('SAMPLE')
            study = package.find('STUDY')
            attributes = {}
            if sample is not None:
                for attr in sample.findall('SAMPLE_ATTRIBUTES/SAMPLE_ATTRIBUTE'):
                    key = re.sub(r'[^a-z0-9]+', '_', get(attr, 'TAG').lower()).strip('_')
                    value = get(attr, 'VALUE')
                    if key and value:
                        attributes.setdefault(key, []).append(value)
            run_accessions = [run.get('accession', '') for run in package.findall('RUN_SET/RUN')]
            rows.append({
                'experiment': experiment.get('accession', ''),
                'runs': ';'.join(run_accessions),
                'biosample': external_id(sample, 'BioSample') if sample is not None else '',
                'bioproject': external_id(study, 'BioProject') if study is not None else '',
                'experiment_title': get(experiment, 'TITLE'),
                'design_description': get(experiment, 'DESIGN/DESIGN_DESCRIPTION'),
                'sample_title': get(sample, 'TITLE') if sample is not None else '',
                'sample_description': get(sample, 'DESCRIPTION') if sample is not None else '',
                'study_title': get(study, 'DESCRIPTOR/STUDY_TITLE') if study is not None else '',
                'study_abstract': get(study, 'DESCRIPTOR/STUDY_ABSTRACT') if study is not None else '',
                'sample_attributes': '; '.join(f'{k}={"|".join(v)}' for k, v in sorted(attributes.items())),
                'env_broad_scale': '|'.join(attributes.get('env_broad_scale', [])),
                'env_local_scale': '|'.join(attributes.get('env_local_scale', []) + attributes.get('local_scale_environmental_context', [])),
                'env_medium': '|'.join(attributes.get('env_medium', []) + attributes.get('environmental_medium', [])),
                'isolation_source': '|'.join(attributes.get('isolation_source', []) + attributes.get('isolation_source_sample', [])),
                'host': '|'.join(attributes.get('host', [])),
                'geo_loc_name': '|'.join(attributes.get('geo_loc_name', [])),
                'depth': '|'.join(attributes.get('depth', [])),
            })
    out = args.snapshot / 'sra_metadata.tsv'
    with out.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} experiment packages -> {out}')


if __name__ == '__main__':
    main()

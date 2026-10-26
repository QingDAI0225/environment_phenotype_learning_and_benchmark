#!/usr/bin/env python3
"""Archive decisive ENA BioSample and experiment fields for reviewed runs."""
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import xml.etree.ElementTree as ET
import requests

ROOT = Path(__file__).resolve().parent / 'data' / 'screen_20261005'
rows = []
for panel, environment in (('canonical', 'soil'), ('challenging', 'wastewater')):
    with (ROOT / f'post_screen_{panel}_remaining.tsv').open(newline='') as f:
        rows += [r for r in csv.DictReader(f, delimiter='\t') if r['environment'] == environment]


def get_xml(accession):
    url = f'https://www.ebi.ac.uk/ena/browser/api/xml/{accession}'
    response = requests.get(url, timeout=25)
    response.raise_for_status()
    return ET.fromstring(response.content), url


def inspect(row):
    sample, sample_url = get_xml(row['biosample'])
    experiment, experiment_url = get_xml(row['experiment'])
    attrs = {x.findtext('TAG'): x.findtext('VALUE')
             for x in sample.findall('.//SAMPLE_ATTRIBUTE')}
    sample_node = sample.find('.//SAMPLE')
    experiment_node = experiment.find('.//EXPERIMENT')
    return {'panel': row['panel'], 'environment': row['environment'],
            'bioproject': row['bioproject'], 'biosample': row['biosample'],
            'experiment': row['experiment'], 'run': row['run'],
            'sample_title': sample_node.findtext('TITLE', '') if sample_node is not None else '',
            'organism': sample.findtext('.//SCIENTIFIC_NAME', ''),
            'isolation_source': attrs.get('isolation_source', ''),
            'sample_material_process': attrs.get('samp_mat_process', ''),
            'sample_model': attrs.get('BioSampleModel', ''),
            'geo_loc_name': attrs.get('geo_loc_name', ''),
            'experiment_title': experiment_node.findtext('TITLE', '') if experiment_node is not None else '',
            'design_description': experiment.findtext('.//DESIGN_DESCRIPTION', ''),
            'library_strategy': experiment.findtext('.//LIBRARY_STRATEGY', ''),
            'library_source': experiment.findtext('.//LIBRARY_SOURCE', ''),
            'library_selection': experiment.findtext('.//LIBRARY_SELECTION', ''),
            'library_construction_protocol': experiment.findtext('.//LIBRARY_CONSTRUCTION_PROTOCOL', ''),
            'instrument_model': experiment.findtext('.//INSTRUMENT_MODEL', ''),
            'sample_url': sample_url, 'experiment_url': experiment_url}


out = []
with ThreadPoolExecutor(max_workers=5) as pool:
    futures = [pool.submit(inspect, r) for r in rows]
    for future in as_completed(futures):
        item = future.result()
        out.append(item)
        print(item['run'], flush=True)
out.sort(key=lambda r: (r['panel'], r['bioproject'], r['biosample']))
with (ROOT / 'deep_review_ena_metadata.tsv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(out[0]), delimiter='\t')
    writer.writeheader()
    writer.writerows(out)

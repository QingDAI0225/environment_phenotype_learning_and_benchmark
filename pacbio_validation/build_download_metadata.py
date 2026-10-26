#!/usr/bin/env python3
"""Join the 305 download targets to raw NCBI/ENA BioSample metadata.

Keep source text and missing values visible. Do not infer case/control labels or
physical units that the archive does not provide.
"""
import csv
from collections import defaultdict
from glob import glob
from pathlib import Path

BASE = Path(__file__).resolve().parent / 'data/screen_20261005'
ROOT = Path(__file__).resolve().parent / 'data'


def read(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


def write(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


def attributes(raw):
    out = {}
    for part in raw.split('; '):
        if '=' in part:
            key, value = part.split('=', 1)
            out[key.strip().lower()] = value.strip()
    return out


def first(*values):
    for value in values:
        if value and value.strip().lower() not in ('missing', 'not applicable', 'not collected', 'na', 'n/a'):
            return value.strip()
    return ''


def distinct(rows, key):
    values = sorted({r[key] for r in rows if r[key]})
    return ' | '.join(values)


confirmed = read(BASE / 'final_confirmed_samples.tsv')
candidates = {r['run']: r for name in ('post_screen_canonical_remaining.tsv',
                                       'post_screen_challenging_remaining.tsv')
              for r in read(BASE / name)}
accepted = {r['biosample'] for r in confirmed}
source = {}
for filename in glob(str(ROOT / '*/sra_metadata.tsv')):
    for record in read(Path(filename)):
        sample = record['biosample']
        if sample in accepted:
            score = sum(bool(record.get(key)) for key in ('sample_title', 'sample_description',
                                                          'sample_attributes', 'study_abstract'))
            old_score = source.get(sample, (-1, None))[0]
            if score > old_score:
                source[sample] = (score, record)
assert len(source) == len(accepted) == 305

out = []
for target in confirmed:
    meta = source[target['biosample']][1]
    attr = attributes(meta['sample_attributes'])
    candidate = candidates[target['run']]
    out.append({
        'panel': target['panel'], 'environment': target['environment'],
        'bioproject': target['bioproject'], 'biosample': target['biosample'],
        'run': target['run'],
        'sample_name': first(meta['sample_title'], attr.get('sample_name', ''),
                             attr.get('submitter_id', '')),
        'sample_description': first(meta['sample_description'], attr.get('sample_description', '')),
        'scientific_name': candidate['scientific_name'],
        'host': first(meta['host'], attr.get('host_scientific_name', ''),
                      attr.get('lab_host', ''), attr.get('host', '')),
        'isolation_source': first(meta['isolation_source'], attr.get('isolation_source', '')),
        'environmental_medium': first(meta['env_medium'], attr.get('environmental_medium', ''),
                                       attr.get('environment_material', ''),
                                       attr.get('bio_material', '')),
        'broad_context': first(meta['env_broad_scale'], attr.get('broad_scale_environmental_context', ''),
                               attr.get('environment_biome', '')),
        'local_context': first(meta['env_local_scale'], attr.get('local_environmental_context', ''),
                               attr.get('local_scale_environmental_context', ''),
                               attr.get('environment_feature', '')),
        'location': first(meta['geo_loc_name'], attr.get('geographic_location_country_and_or_sea', ''),
                          attr.get('geographic_location', '')),
        'region_or_site': first(attr.get('geographic_location_region_and_locality', ''),
                                attr.get('name_of_the_sampling_site', ''), attr.get('site_name', ''),
                                attr.get('sampling_station_label', '')),
        'collection_date': attr.get('collection_date', ''),
        'depth_as_submitted': first(meta['depth'], attr.get('geographic_location_depth', ''),
                                    attr.get('depth', '')),
        'latitude_longitude': first(attr.get('lat_lon', ''),
                                    attr.get('latitude_and_longitude', '')),
        'age_as_submitted': attr.get('age', ''),
        'sex_as_submitted': first(attr.get('sex', ''), attr.get('host_sex', '')),
        'replicate': attr.get('replicate', ''),
        'day': attr.get('day', ''),
        'time_sampled': attr.get('time_sampled', ''),
        'sewage_type': attr.get('sewage_type', ''),
        'study_title': meta['study_title'],
        'study_abstract': meta['study_abstract'],
        'experiment_title': meta['experiment_title'],
        'platform': candidate['model'],
        'library_source': candidate['library_source'],
        'library_strategy': 'WGS',
        'sra_spots': candidate['spots'],
        'sra_avg_length_nt': candidate['avg_length'],
        'sra_size_mb': candidate['size_mb'],
        'release_date': candidate['release_date'],
        'reads_ge_4kb_directly_observed': target['reads_ge_4kb_observed'],
        'screen_panel_reason': candidate['panel_reason'],
        'raw_sample_attributes': meta['sample_attributes'],
        'biosample_url': target['biosample_url'],
        'publication_url': target['publication_url'],
        'fastq_url': target['public_fastq_url'],
        'download_relative_path': '/'.join((target['panel'], target['environment'],
                                           target['bioproject'], target['biosample'],
                                           target['run'] + '.fastq.gz')),
    })

out.sort(key=lambda r: (r['panel'], r['environment'], r['bioproject'], r['biosample']))
write(BASE / 'download_sample_metadata.tsv', out)

groups = defaultdict(list)
for row in out:
    groups[(row['panel'], row['environment'], row['bioproject'])].append(row)
projects = []
for (panel, env, project), rows in sorted(groups.items()):
    projects.append({
        'panel': panel, 'environment': env, 'bioproject': project,
        'biosample_count': len(rows),
        'biosamples': ','.join(r['biosample'] for r in rows),
        'study_title': rows[0]['study_title'],
        'sample_names': distinct(rows, 'sample_name'),
        'sample_descriptions': distinct(rows, 'sample_description'),
        'hosts': distinct(rows, 'host'),
        'isolation_sources': distinct(rows, 'isolation_source'),
        'environmental_media': distinct(rows, 'environmental_medium'),
        'broad_contexts': distinct(rows, 'broad_context'),
        'local_contexts': distinct(rows, 'local_context'),
        'locations': distinct(rows, 'location'),
        'regions_or_sites': distinct(rows, 'region_or_site'),
        'collection_dates': distinct(rows, 'collection_date'),
        'depths_as_submitted': distinct(rows, 'depth_as_submitted'),
        'ages_as_submitted': distinct(rows, 'age_as_submitted'),
        'sexes_as_submitted': distinct(rows, 'sex_as_submitted'),
        'replicates': distinct(rows, 'replicate'),
        'days': distinct(rows, 'day'),
        'sewage_types': distinct(rows, 'sewage_type'),
        'screen_panel_reasons': distinct(rows, 'screen_panel_reason'),
        'study_abstract': rows[0]['study_abstract'],
        'publication_url': rows[0]['publication_url'],
    })
write(BASE / 'download_project_metadata.tsv', projects)
print(f'{len(out)} sample rows, {len(projects)} panel/environment/project groups')

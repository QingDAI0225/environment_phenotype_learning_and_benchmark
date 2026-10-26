#!/usr/bin/env python3
"""Make reproducible broad PacBio habitat candidate tables from an SRA snapshot.

Rows are candidates, never proof of CCS/HiFi or 2,000 reads of at least 4 kb.
The full run audit is retained so every inclusion/exclusion can be revisited.
"""

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path


def match(pattern, value):
    return bool(re.search(pattern, value, re.I))


HABITAT = {
    'gut': r'\b(gut|intestinal|intestin\w*|feces|faeces|fecal|faecal|stool|cecum|caecum|colon|colorect\w*|duoden\w*|ileum|rumen|digestive tract)\b',
    'wastewater': r'\b(wastewater|waste water|sewage|sewer|activated sludge|waste activated sludge|wastewater sludge|effluent|influent|digester|biogas|anaerobic digestion|wastewater treatment|wwtp)\b',
    'freshwater': r'\b(freshwater|fresh water|lake|river|reservoir|stream|wetland|pond|groundwater|aquifer|limnetic|lacustrine|meltwater)\b',
    'marine': r'\b(marine|seawater|sea water|ocean|estuar\w*|coastal|pelagic|deep.sea|sea ice|brackish|salt marsh)\b',
    'soil': r'\b(soil|rhizosphere|permafrost|peat|topsoil|biocrust|forest litter|landfill soil)\b',
}
ORDER = ['gut', 'wastewater', 'freshwater', 'marine', 'soil']
EXCLUDE = {
    'amplicon_or_marker': r'\b(amplicon|16s\s*r\s*rna|18s\s*r\s*rna|its\s*(?:region|amplicon)|marker.gene|full.length\s*16s)\b',
    'culture_or_enrichment': r'\b(non.axenic culture|xenic culture|axenic culture|cultured|co.culture|monoculture|isolated strain|pure culture|enriched culture|enrichment|consortium|consortia|culture collection|laboratory culture|lab culture|microcosm)\b',
    'derived_genome': r'\b(\bmag\b|\bsag\b|metagenome.assembled genome|single.cell amplified genome|genome assembly of|genome sequencing and assembly)\b',
    'mock_or_synthetic': r'\b(mock communit\w*|synthetic communit\w*|synthetic metagenome|artificial communit\w*|spike.in|zymobiomics|pooled human gut microbiome standards?)\b',
    'viral_only': r'\b(virome|viral metagenome|virus.enriched)\b',
}
CHALLENGE = {
    'gut': r'\b(sheep|chicken|pig|swine|cattle|bovine|cow|rumen|goat|mouse|mice|rat|bird|fish|crab|insect|termite|manatee|panda|zebrafish|non.human|wildlife|monkey|macaque|gibbon)\b',
    'marine': r'\b(polar|arctic|antarctic|fram strait|deep.sea|hydrothermal|vent|sediment|sea ice|estuar\w*|salt marsh|brackish|microbial mat|seaweed|macroalga|coral|sponge)\b',
    'freshwater': r'\b(pollut\w*|contaminat\w*|eutroph\w*|bloom|wetland|stream biofilm|lake sediment|river sediment|hot spring|geothermal|groundwater|aquifer|mat)\b',
    'soil': r'\b(antarctic|arctic|geothermal|contaminat\w*|oil|rhizosphere|root|litter|peat|permafrost|saline|desert|biocrust|wetland|vernal pool|mine tailing|landfill|pool(?:ed)? (?:all )?layers?)\b',
    'wastewater': r'\b(biogas|digester|anaerobic digestion|industrial|sulf\w*|treated microcosm|enriched|fermentation bioreactor)\b',
}
FIELDS = [
    'panel', 'environment', 'bioproject', 'biosample', 'run', 'experiment',
    'model', 'spots', 'avg_length', 'size_mb', 'release_date',
    'scientific_name', 'sample_title', 'isolation_source', 'env_medium',
    'experiment_title', 'study_title', 'habitat_evidence', 'panel_reason',
    'read_length_priority', 'ccs_metadata', 'screen_status', 'review_flags',
    'sra_url', 'biosample_url',
]


def numeric(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def context(info, meta):
    specimen = ' '.join([
        info['ScientificName'], info['SampleName'], meta['sample_title'],
        meta['sample_description'], meta['env_broad_scale'], meta['env_local_scale'],
        meta['env_medium'], meta['isolation_source'], meta['host'],
        meta['experiment_title'],
    ])
    broad = ' '.join([specimen, meta['design_description'], meta['study_title']])
    return specimen, broad


def classify(info, meta):
    specimen, broad = context(info, meta)
    direct = [h for h in ORDER if match(HABITAT[h], specimen)]
    broad_matches = [h for h in ORDER if match(HABITAT[h], broad)]
    if not direct and not broad_matches:
        return '', '', '', 'no_habitat_keyword'
    # Sample taxon and material take precedence over potentially unrelated study context.
    taxon = info['ScientificName']
    taxon_hits = [h for h in ORDER if match(HABITAT[h], taxon)]
    environment = (taxon_hits or direct or broad_matches)[0]
    evidence = 'scientific_name' if taxon_hits else ('sample_or_experiment' if direct else 'design_or_study')
    flags = []
    if len(direct) > 1:
        flags.append('multiple_habitat_words')
    if evidence == 'design_or_study':
        flags.append('habitat_from_study_only')

    sample_specific = ' '.join([
        meta['sample_title'], meta['sample_description'], meta['env_medium'],
        meta['env_local_scale'], meta['isolation_source'], meta['host'],
        meta['experiment_title'], meta['design_description'],
    ])
    study_specific = sample_specific + ' ' + meta['study_title']
    # A positive exclusion is retained in the complete audit but withheld from both tables.
    exclusion = []
    for key, pattern in EXCLUDE.items():
        # Mixed-methods papers may mention amplicons or MAGs in their study title
        # even when this particular experiment is shotgun source material.
        searchable = study_specific if key == 'culture_or_enrichment' else sample_specific
        if match(pattern, searchable):
            exclusion.append(key)
    if match(r'\b(zymobiomics|pooled human gut microbiome standards?)\b', meta['study_title']):
        exclusion.append('reference_standard_project')
    if info['Model'].lower() == 'onso':
        exclusion.append('onso_short_read')
    if numeric(info['spots']) < 2000:
        exclusion.append('fewer_than_2000_spots')
    if numeric(info['avgLength']) < 4000:
        exclusion.append('mean_read_length_below_4kb')
    if not info['BioSample']:
        exclusion.append('missing_biosample')
    if not info['BioProject']:
        exclusion.append('missing_bioproject')
    if not match(r'\b(metagenom\w*|microbiom\w*|microbial communit\w*)\b', taxon):
        exclusion.append('organism_taxon_requires_review')
    if environment == 'freshwater' and match(
        r'\b(sediment|mat|mud|saltern|hypersaline|salt marsh|bioreactor|column reactor)\b',
        sample_specific + ' ' + meta['study_title']):
        exclusion.append('not_freshwater_water_column')
    if environment == 'marine' and match(
        r'\b(gill|mussel|coral|sponge|sediment|seaweed|macroalga|kelp|symbiont|esophageal gland)\b',
        sample_specific + ' ' + meta['study_title']):
        exclusion.append('not_marine_water_column')
    if environment == 'gut' and match(r'\b(capsule|probiotic)\b', sample_specific):
        exclusion.append('not_gut_source_material')
    if environment == 'freshwater' and info['BioProject'] in {
        'PRJNA386101', 'PRJNA693796', 'PRJDB6656', 'PRJNA1289881',
    }:
        exclusion.append('documented_culture_or_subreads_in_readme')
    if info['BioProject'] == 'PRJNA674982':
        exclusion.append('overlaps_ont_core_panel')
    if exclusion:
        return environment, evidence, '', ';'.join(sorted(set(flags + exclusion)))

    # Challenging status follows specimen context, not the BioProject label alone.
    challenge_text = ' '.join([
        taxon, meta['sample_title'], meta['sample_description'],
        meta['env_medium'], meta['isolation_source'], meta['experiment_title'],
        meta['design_description'], meta['host'], meta['study_title'],
    ])
    reason = ''
    if environment == 'gut' and meta['host'] and not match(r'\b(homo sapiens|human|not applicable|missing)\b', meta['host']):
        reason = 'nonhuman_host'
    elif match(CHALLENGE[environment], challenge_text):
        reason = 'boundary_context_keyword'
    panel = 'challenging' if reason else 'canonical'
    if not reason:
        reason = 'no_boundary_keyword_found'
    return environment, evidence, panel, ';'.join(flags)


def run_rank(info, meta):
    text = ' '.join([meta['experiment_title'], meta['design_description'], meta['sample_description']])
    return (
        int(bool(match(r'\b(hifi|ccs|circular consensus)\b', text))),
        int(numeric(info['avgLength']) >= 4000),
        numeric(info['spots']),
        numeric(info['avgLength']),
        info['Run'],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--snapshot', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--ont-core-manifest', type=Path)
    parser.add_argument('--ont-challenge-projects', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    excluded_projects = set()
    excluded_biosamples = set()
    if args.ont_core_manifest:
        with args.ont_core_manifest.open() as handle:
            for row in csv.DictReader(handle, delimiter='\t'):
                excluded_biosamples.add(row['biosample_accession'])
                excluded_projects.update(re.findall(r'PRJ(?:NA|EB|DB)\d+', row['benchmark_project_id']))
    if args.ont_challenge_projects:
        with args.ont_challenge_projects.open() as handle:
            excluded_projects.update(r['bioproject'] for r in csv.DictReader(handle, delimiter='\t'))
    meta = {r['experiment']: r for r in csv.DictReader(
        (args.snapshot / 'sra_metadata.tsv').open(), delimiter='\t')}
    infos = list(csv.DictReader((args.snapshot / 'strict_runinfo.csv').open()))
    # Keep one representative run per BioSample; all runs remain in the audit.
    by_sample = defaultdict(list)
    audit = []
    for info in infos:
        m = meta.get(info['Experiment'])
        if m is None:
            raise ValueError(f"Missing XML for {info['Experiment']}")
        environment, evidence, panel, flags = classify(info, m)
        if info['BioProject'] in excluded_projects or info['BioSample'] in excluded_biosamples:
            flags = ';'.join(filter(None, [flags, 'overlaps_ont_project_or_biosample']))
            panel = ''
        record = {'info': info, 'meta': m, 'environment': environment,
                  'evidence': evidence, 'panel': panel, 'flags': flags}
        audit.append(record)
        if environment and panel and info['BioSample']:
            by_sample[info['BioSample']].append(record)
    selected = []
    for rows in by_sample.values():
        selected.append(max(rows, key=lambda x: run_rank(x['info'], x['meta'])))
    panel_by_project = defaultdict(set)
    for record in selected:
        panel_by_project[record['info']['BioProject']].add(record['panel'])

    def output_row(record):
        i, m = record['info'], record['meta']
        text = ' '.join([m['experiment_title'], m['design_description'], m['sample_description']])
        ccs = 'mentioned' if match(r'\b(hifi|ccs|circular consensus)\b', text) else 'not_mentioned'
        flags = set(filter(None, record['flags'].split(';')))
        if numeric(i['avgLength']) < 4000:
            flags.add('mean_length_below_4kb')
        if ccs == 'not_mentioned':
            flags.add('ccs_not_documented_in_sra_text')
        if len(panel_by_project[i['BioProject']]) > 1:
            flags.add('project_spans_panels')
        if ccs == 'not_mentioned' and match(r'\b(subreads?|polymerase reads?)\b', text):
            flags.add('possible_raw_subreads')
        status = 'candidate_requires_read_and_source_review'
        return {
            'panel': record['panel'], 'environment': record['environment'],
            'bioproject': i['BioProject'], 'biosample': i['BioSample'],
            'run': i['Run'], 'experiment': i['Experiment'], 'model': i['Model'],
            'spots': i['spots'], 'avg_length': i['avgLength'], 'size_mb': i['size_MB'],
            'release_date': i['ReleaseDate'], 'scientific_name': i['ScientificName'],
            'sample_title': m['sample_title'], 'isolation_source': m['isolation_source'],
            'env_medium': m['env_medium'], 'experiment_title': m['experiment_title'],
            'study_title': m['study_title'], 'habitat_evidence': record['evidence'],
            'panel_reason': 'nonhuman_host' if record['panel'] == 'challenging' and
            record['environment'] == 'gut' and m['host'] and
            not match(r'\b(homo sapiens|human|not applicable|missing)\b', m['host']) else
            ('boundary_keyword' if record['panel'] == 'challenging' else 'typical_keyword'),
            'read_length_priority': 'mean_ge_4kb' if numeric(i['avgLength']) >= 4000 else 'mean_lt_4kb',
            'ccs_metadata': ccs, 'screen_status': status,
            'review_flags': ';'.join(sorted(flags)),
            'sra_url': 'https://www.ncbi.nlm.nih.gov/sra/' + i['Run'],
            'biosample_url': 'https://www.ncbi.nlm.nih.gov/biosample/' + i['BioSample'],
        }

    for panel in ('canonical', 'challenging'):
        rows = [output_row(x) for x in selected if x['panel'] == panel]
        rows.sort(key=lambda x: (ORDER.index(x['environment']), x['bioproject'], x['biosample']))
        with (args.output / f'{panel}_candidates.tsv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter='\t')
            writer.writeheader(); writer.writerows(rows)
        print(panel, 'BioSamples', len(rows), 'BioProjects', len({x['bioproject'] for x in rows}),
              'by habitat', dict(Counter(x['environment'] for x in rows)))
    audit_fields = ['run', 'experiment', 'bioproject', 'biosample', 'scientific_name',
                    'model', 'spots', 'avg_length', 'environment', 'panel', 'flags']
    with (args.output / 'all_runs_screen_audit.tsv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=audit_fields, delimiter='\t')
        writer.writeheader()
        for x in audit:
            i = x['info']
            writer.writerow({'run': i['Run'], 'experiment': i['Experiment'],
                             'bioproject': i['BioProject'], 'biosample': i['BioSample'],
                             'scientific_name': i['ScientificName'], 'model': i['Model'],
                             'spots': i['spots'], 'avg_length': i['avgLength'],
                             'environment': x['environment'], 'panel': x['panel'],
                             'flags': x['flags']})
    print('all runs', len(audit), 'selected BioSamples', len(selected))


if __name__ == '__main__':
    main()

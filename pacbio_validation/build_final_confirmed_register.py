#!/usr/bin/env python3
"""Build a conservative, accession-level final register from archived evidence.

The decision overrides encode source/literature review. A row is accepted only
when its public FASTQ passes the read test and CCS/HiFi identity is supported by
the original filename, FASTQ header, or a source paper tied to the project.
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'data' / 'screen_20261005'


def read(name):
    with (ROOT / name).open(newline='') as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


def write(name, rows, fields):
    with (ROOT / name).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


# Project-level specimen or method decisions that metadata keyword matching
# cannot resolve. "paper_ccs" means the cited primary source says HiFi/CCS.
OVERRIDE = {
    'PRJNA343144': ('exclude', 'Older RS II raw polymerase data; original bas.h5 files do not establish CCS.', ''),
    'PRJNA362284': ('exclude', 'Original PacBio bax.h5 polymerase files; study explicitly labels raw reads.', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC6712665/'),
    'PRJNA689363': ('unresolved', 'Human gut source plausible, but generic FASTQ and no independent CCS proof.', ''),
    'PRJNA717332': ('unresolved', 'Study reports PacBio Sequel data without identifying these BAM files as CCS.', 'https://doi.org/10.1038/s41419-021-03829-y'),
    'PRJNA1365828': ('unresolved', 'Infant stool source; no public ENA FASTQ for direct read-length check and no CCS marker.', ''),
    'PRJNA1480782': ('unresolved', 'Submitted filename says HiFi but ENA provides no public FASTQ for per-sample read-length check.', ''),
    'PRJEB85938': ('unresolved', 'Sewage sludge source plausible; generic FASTQ does not distinguish PacBio CCS from polymerase reads.', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC12853721/'),
    'PRJDB10427': ('exclude', 'BioProject describes cultured antimicrobial-resistant bacterial isolates, not direct community metagenomes.', 'https://www.ncbi.nlm.nih.gov/bioproject/PRJDB10427'),
    'PRJDB13037': ('unresolved', 'Activated-sludge source, but generic reads lack CCS/HiFi identity.', ''),
    'PRJNA1122930': ('exclude', 'DNA stable-isotope-probing fractions are experimentally selected, not direct canonical mixed liquor.', 'https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1122930'),
    'PRJNA1508251': ('unresolved', 'Original filenames identify HiFi, but ENA supplies no public FASTQ to verify 2,000 reads >=4 kb per sample.', ''),
    'PRJEB111923': ('unresolved', 'Wastewater samples include 48-hour incubations; direct untreated-community source and phage enrichment are not resolved.', ''),
    'PRJNA1405957': ('unresolved', 'Red panda fecal source; no public ENA FASTQ for individual length validation and no CCS filename.', ''),
    'PRJNA1365164': ('unresolved', 'Manatee gut source and HiFi filename; no public ENA FASTQ for individual length validation.', ''),
    'PRJNA390542': ('unresolved', 'Old RS II mouse fecal dataset lacks project-specific CCS proof.', ''),
    'PRJNA797241': ('unresolved', 'Direct peat raw PacBio reads reported, but no CCS/HiFi identity established.', 'https://doi.org/10.1016/j.soilbio.2024.109345'),
    'PRJNA1315331': ('exclude', 'Named cyanobacterial strain and associates maintained as a culture.', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC8354539/'),
    'PRJNA1315673': ('exclude', 'Named cyanobacterial strain and associates maintained as a culture.', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC8354539/'),
    'PRJNA1315919': ('exclude', 'Named cyanobacterial strain and associates maintained as a culture.', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC8354539/'),
    'PRJNA1315992': ('exclude', 'Named cyanobacterial strain and associates maintained as a culture.', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC8354539/'),
    'PRJNA1316266': ('exclude', 'Named cyanobacterial strain and associates maintained as a culture.', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC8354539/'),
    'PRJNA1316795': ('exclude', 'Named cyanobacterial strain and associates maintained as a culture.', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC8354539/'),
}

PAPER_CCS = {
    'PRJNA1425911': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC13320488/',
    'PRJNA754443': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC9176275/',
    'PRJEB50473': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC9202402/',
    'PRJNA1052403': 'https://doi.org/10.1038/s41467-024-51864-y',
    'PRJDB11069': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC8919816/',
    'PRJEB66156': 'https://www.ncbi.nlm.nih.gov/bioproject/PRJEB66156',
    'PRJEB60080': 'https://www.ncbi.nlm.nih.gov/bioproject/PRJEB60080',
    'PRJNA595610': 'https://doi.org/10.1038/s41587-021-01130-z',
    'PRJNA748109': 'https://doi.org/10.1093/gigascience/giac116',
    'PRJEB41592': 'https://doi.org/10.7717/peerj.11721',
    'PRJEB52171': 'https://doi.org/10.1038/s41396-023-01461-6',
    'PRJEB58071': 'https://doi.org/10.1038/s43705-023-00324-7',
    'PRJEB67368': 'https://doi.org/10.1038/s41467-025-56203-3',
}

candidate = read('post_screen_canonical_remaining.tsv') + read('post_screen_challenging_remaining.tsv')
read_checks = {r['run']: r for r in read('all_four_environment_read_audit.tsv')}
papers = {r['bioproject']: r for r in read('all_candidate_publication_search.tsv')}
deep = {(r['panel'], r['environment'], r['run']): r for r in read('deep_review_samples.tsv')}
assert len(candidate) == 507 and len(read_checks) == 506

results = []
for row in candidate:
    key = (row['panel'], row['environment'], row['run'])
    run = read_checks.get(row['run'], {'first_header': '', 'result': 'not_checked',
                                       'tested_reads': '', 'qualifying_reads': '', 'url': ''})
    project = row['bioproject']
    pub = papers.get(project, {})
    linked_paper = ('https://doi.org/' + pub['doi']) if pub.get('doi') else ''
    paper = PAPER_CCS.get(project) or linked_paper
    marker = ('/ccs' in run['first_header'].lower() or
              row['file_identity_evidence'] == 'filename_hifi_or_ccs' or
              project in PAPER_CCS)
    if row['panel'] == 'canonical' and row['environment'] == 'freshwater':
        decision, reason = 'excluded', 'Canonical freshwater intentionally left empty by the agreed panel definition.'
    elif key in deep:
        decision = {'accept': 'confirmed', 'exclude': 'excluded', 'unresolved': 'unresolved'}[deep[key]['decision']]
        reason = deep[key]['evidence_note']
        paper = deep[key]['paper_url'] or paper
    elif project in OVERRIDE:
        status, reason, url = OVERRIDE[project]
        decision = {'exclude': 'excluded', 'unresolved': 'unresolved'}[status]
        paper = url or paper
    elif row['run'] == 'SRR20115229':
        decision, reason = 'unresolved', 'This extra chicken-cecum run is absent from the source paper\'s explicit HiFi accession list.'
    elif run['result'] != 'passes_read_count_and_length':
        decision, reason = 'unresolved', 'No ENA FASTQ URL; per-sample >=2,000 reads >=4 kb was not directly checked.'
    elif not marker:
        decision, reason = 'unresolved', 'Direct source is plausible but original FASTQ/header and linked literature do not establish CCS/HiFi.'
    else:
        decision, reason = 'confirmed', 'Direct environmental shotgun source; CCS/HiFi marker plus streamed public FASTQ read check.'
    results.append({
        'panel': row['panel'], 'environment': row['environment'],
        'bioproject': project, 'biosample': row['biosample'], 'run': row['run'],
        'decision': decision, 'reason': reason,
        'source_title': row['study_title'], 'sample_title': row['sample_title'],
        'isolation_source': row['isolation_source'],
        'original_file_evidence': row['file_identity_evidence'],
        'first_fastq_header': run['first_header'],
        'reads_tested': run['tested_reads'],
        'reads_ge_4kb_observed': run['qualifying_reads'],
        'read_test_result': run['result'],
        'publication_url': paper,
        'publication_evidence': ('primary_or_source_explicit_hifi' if project in PAPER_CCS else
                                 'deep_reviewed' if key in deep and deep[key]['paper_url'] else
                                 'accession_search_hit_only' if pub.get('doi') else 'no_accession_search_hit'),
        'accession_publication_search_url': pub.get('search_url', ''),
        'sra_url': row['sra_url'], 'biosample_url': row['biosample_url'],
        'public_fastq_url': run['url'],
    })

fields = list(results[0])
write('final_all_sample_decisions.tsv', results, fields)
for status, name in [('confirmed', 'final_confirmed_samples.tsv'),
                     ('unresolved', 'final_unresolved_samples.tsv'),
                     ('excluded', 'final_excluded_samples.tsv')]:
    write(name, [r for r in results if r['decision'] == status], fields)
for panel in ('canonical', 'challenging'):
    write(f'final_{panel}.tsv',
          [r for r in results if r['decision'] == 'confirmed' and r['panel'] == panel], fields)

groups = defaultdict(list)
for row in results:
    groups[(row['panel'], row['environment'])].append(row)
summary = []
for panel in ('canonical', 'challenging'):
    for env in ('freshwater', 'gut', 'marine', 'soil', 'wastewater'):
        group = groups[(panel, env)]
        line = {'panel': panel, 'environment': env}
        for status in ('confirmed', 'unresolved', 'excluded'):
            subset = [r for r in group if r['decision'] == status]
            line[status + '_biosamples'] = len({r['biosample'] for r in subset})
            line[status + '_bioprojects'] = len({r['bioproject'] for r in subset})
        summary.append(line)
write('final_summary.tsv', summary, list(summary[0]))

projects = defaultdict(list)
for row in results:
    projects[(row['panel'], row['environment'], row['bioproject'])].append(row)
project_rows = []
for (panel, env, project), rows in sorted(projects.items()):
    project_rows.append({'panel': panel, 'environment': env, 'bioproject': project,
                         'confirmed': sum(r['decision'] == 'confirmed' for r in rows),
                         'unresolved': sum(r['decision'] == 'unresolved' for r in rows),
                         'excluded': sum(r['decision'] == 'excluded' for r in rows),
                         'publication_url': rows[0]['publication_url'],
                         'publication_evidence': rows[0]['publication_evidence'],
                         'accession_publication_search_url': rows[0]['accession_publication_search_url'],
                         'decision_reason': ' | '.join(dict.fromkeys(r['reason'] for r in rows))})
write('final_project_review.tsv', project_rows, list(project_rows[0]))
for line in summary:
    print('\t'.join(map(str, line.values())))
print('Total', Counter(r['decision'] for r in results))

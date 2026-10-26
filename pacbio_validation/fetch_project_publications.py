#!/usr/bin/env python3
"""Archive Europe PMC exact-accession search results for deep-review projects."""
import csv
import html
import requests
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'data' / 'screen_20261005'
with (ROOT / 'deep_review_project_evidence.tsv').open(newline='') as f:
    projects = list(csv.DictReader(f, delimiter='\t'))
results = []
for project in projects:
    accession = project['bioproject']
    query = f'"{accession}"'
    response = requests.get('https://www.ebi.ac.uk/europepmc/webservices/rest/search',
                            params={'query': query, 'format': 'json', 'pageSize': 10},
                            timeout=30)
    response.raise_for_status()
    payload = response.json()
    hits = payload['resultList']['result']
    if not hits:
        hits = [{}]
    for hit in hits:
        results.append({'bioproject': accession, 'query': query,
                        'hit_count': payload['hitCount'],
                        'title': html.unescape(hit.get('title', '')),
                        'doi': hit.get('doi', ''), 'pmid': hit.get('pmid', ''),
                        'pmcid': hit.get('pmcid', ''),
                        'search_url': 'https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=%22'
                                      + accession + '%22&format=json&pageSize=10'})
with (ROOT / 'project_publication_search.tsv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0]), delimiter='\t')
    writer.writeheader()
    writer.writerows(results)
print('searched', len(projects), 'BioProjects;', sum(int(r['hit_count']) == 0 for r in results),
      'without accession hits')

#!/usr/bin/env python3
"""Archive exact-BioProject Europe PMC searches for the final candidate review."""
import csv
import html
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent / 'data' / 'screen_20261005'


def read(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


rows = [r for panel in ('canonical', 'challenging')
        for r in read(ROOT / f'post_screen_{panel}_remaining.tsv')
        if panel == 'challenging' or r['environment'] != 'freshwater']
projects = sorted({r['bioproject'] for r in rows})


def search(accession):
    query = '"' + accession + '"'
    response = requests.get('https://www.ebi.ac.uk/europepmc/webservices/rest/search',
                            params={'query': query, 'format': 'json', 'pageSize': 10},
                            timeout=30)
    response.raise_for_status()
    payload = response.json()
    hits = payload['resultList']['result'] or [{}]
    return [{'bioproject': accession, 'hit_count': payload['hitCount'],
             'title': html.unescape(hit.get('title', '')),
             'doi': hit.get('doi', ''), 'pmid': hit.get('pmid', ''),
             'pmcid': hit.get('pmcid', ''),
             'search_url': response.url} for hit in hits]


results = []
with ThreadPoolExecutor(max_workers=4) as pool:
    futures = {pool.submit(search, accession): accession for accession in projects}
    for number, future in enumerate(as_completed(futures), 1):
        results.extend(future.result())
        if number % 20 == 0:
            print(number, '/', len(projects), flush=True)
results.sort(key=lambda r: (r['bioproject'], r['doi'], r['title']))
with (ROOT / 'all_candidate_publication_search.tsv').open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(results[0]), delimiter='\t')
    writer.writeheader()
    writer.writerows(results)
print('complete', len(projects), 'BioProjects')

#!/usr/bin/env python3
"""Snapshot every SRA experiment in the strict PacBio metagenomic WGS query.

Uses only the Python standard library. Cached XML batches permit offline replay.
NCBI permits up to three E-utilities requests/second without an API key.
"""

import argparse
import csv
import gzip
import io
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
QUERY = "PACBIO_SMRT[Platform] AND METAGENOMIC[Source] AND WGS[Strategy]"


def request(endpoint, params):
    url = BASE + endpoint + "?" + urllib.parse.urlencode(params)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "pacbio-validation-metadata-audit/1.0"}),
                timeout=120,
            ) as response:
                return response.read()
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--query", default=QUERY)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    query_path = out / 'query.json'
    if query_path.exists():
        raise SystemExit('Snapshot directory already exists; choose a new directory to avoid mixing NCBI result versions')
    search = json.loads(request("esearch.fcgi", {
        "db": "sra", "term": args.query, "retmode": "json", "retmax": 0, "usehistory": "y"
    }))['esearchresult']
    count = int(search['count'])
    query_path.write_text(json.dumps({
        "query": args.query, "experiment_count": count,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "endpoints": ["ESearch", "EFetch runinfo", "EFetch XML"],
    }, indent=2) + "\n")
    run_rows = []
    columns = None
    for start in range(0, count, args.batch_size):
        params = {
            "db": "sra", "WebEnv": search['webenv'], "query_key": search['querykey'],
            "retstart": start, "retmax": args.batch_size,
        }
        xml_path = out / f"sra_xml_{start:05d}.xml.gz"
        data = request("efetch.fcgi", {**params, "retmode": "xml"})
        with gzip.open(xml_path, "wb") as handle:
            handle.write(data)
        time.sleep(.36)
        csv_data = request("efetch.fcgi", {**params, "rettype": "runinfo", "retmode": "text"})
        chunk = list(csv.DictReader(io.StringIO(csv_data.decode())))
        if chunk and columns is None:
            columns = list(chunk[0])
        run_rows.extend(chunk)
        print(f"{start + args.batch_size}/{count}: {len(run_rows)} runs", flush=True)
        time.sleep(.36)
    with (out / "strict_runinfo.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(run_rows)


if __name__ == "__main__":
    main()

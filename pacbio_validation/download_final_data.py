#!/usr/bin/env python3
"""Download every strictly confirmed PacBio FASTQ, with resume and size checks.

Use the frozen accepted register. A completed file is trusted only if its byte
size equals the ENA HTTP Content-Length; transient downloads stay as .part.
"""
import argparse
import csv
import os
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = Path(__file__).resolve().parent
SOURCE = BASE / 'data/screen_20261005/final_confirmed_samples.tsv'
SCREEN = BASE / 'data/screen_20261005'
FIELDS = ('panel', 'environment', 'bioproject', 'biosample', 'run',
          'url', 'relative_path', 'expected_bytes', 'actual_bytes',
          'status', 'error', 'updated_utc')
LOCK = threading.Lock()


def stamp():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def expected_size(url):
    request = urllib.request.Request(url, method='HEAD', headers={'User-Agent': 'pacbio-validation/1.0'})
    with urllib.request.urlopen(request, timeout=45) as response:
        size = response.headers.get('Content-Length')
        if not size:
            raise ValueError('missing HTTP Content-Length')
        return int(size)


def download_one(item, root, known_size=None):
    relative = Path(item['panel']) / item['environment'] / item['bioproject'] / item['biosample'] / (item['run'] + '.fastq.gz')
    dest = root / relative
    part = dest.with_suffix(dest.suffix + '.part')
    result = {key: item.get(key, '') for key in ('panel', 'environment', 'bioproject', 'biosample', 'run')}
    result.update(url=item['public_fastq_url'], relative_path=str(relative),
                  expected_bytes='', actual_bytes='', status='failed', error='', updated_utc=stamp())
    try:
        size = known_size if known_size is not None else expected_size(item['public_fastq_url'])
        result['expected_bytes'] = size
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size == size:
            result.update(actual_bytes=size, status='already_complete', updated_utc=stamp())
            return result
        if dest.exists():
            dest.replace(part)
        if part.exists() and part.stat().st_size > size:
            part.unlink()
        if part.exists() and part.stat().st_size == size:
            with part.open('rb') as handle:
                if handle.read(2) == b'\x1f\x8b':
                    part.replace(dest)
                    result.update(actual_bytes=size, status='downloaded', updated_utc=stamp())
                    return result
            part.unlink()
        command = ['curl', '--fail', '--location', '--silent', '--show-error',
                   '--continue-at', '-', '--retry', '5', '--retry-delay', '5',
                   '--retry-all-errors', '--connect-timeout', '30',
                   '--output', str(part), item['public_fastq_url']]
        completed = subprocess.run(command, capture_output=True, text=True)
        actual = part.stat().st_size if part.exists() else 0
        result['actual_bytes'] = actual
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.strip()[-500:] or f'curl exited {completed.returncode}')
        if actual != size:
            raise RuntimeError(f'byte-size mismatch: received {actual}, expected {size}')
        with part.open('rb') as handle:
            if handle.read(2) != b'\x1f\x8b':
                raise RuntimeError('download lacks gzip signature')
        part.replace(dest)
        result.update(status='downloaded', updated_utc=stamp())
    except Exception as exc:
        result.update(error=str(exc), updated_utc=stamp())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=BASE / 'downloads')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--environment', help='Optional environment to download first/alone')
    args = parser.parse_args()
    with SOURCE.open(newline='') as handle:
        rows = list(csv.DictReader(handle, delimiter='\t'))
    sizes = {}
    for source in ('post_screen_canonical_remaining.tsv', 'post_screen_challenging_remaining.tsv'):
        with (SCREEN / source).open(newline='') as handle:
            sizes.update({r['run']: float(r['size_mb'] or 'inf') for r in csv.DictReader(handle, delimiter='\t')})
    if args.environment:
        rows = [r for r in rows if r['environment'] == args.environment]
    else:
        priority = {'freshwater': 0, 'marine': 1, 'soil': 2, 'wastewater': 3, 'gut': 4}
        rows.sort(key=lambda r: (priority[r['environment']], sizes.get(r['run'], float('inf')),
                                 r['panel'], r['bioproject'], r['biosample']))
    assert rows and all(r['public_fastq_url'].startswith('https://') for r in rows)
    args.output.mkdir(parents=True, exist_ok=True)
    known_sizes = {}
    size_manifest = args.output / 'remote_size_manifest.tsv'
    if size_manifest.exists():
        with size_manifest.open(newline='') as handle:
            known_sizes = {r['run']: int(r['fastq_bytes'])
                           for r in csv.DictReader(handle, delimiter='\t')
                           if r.get('fastq_bytes')}
    status_path = args.output / 'download_status.tsv'
    new_file = not status_path.exists() or status_path.stat().st_size == 0
    with status_path.open('a', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter='\t')
        if new_file:
            writer.writeheader()
        completed_results = []
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(download_one, row, args.output,
                                       known_sizes.get(row['run'])): row for row in rows}
            for index, future in enumerate(as_completed(futures), 1):
                result = future.result()
                completed_results.append(result)
                with LOCK:
                    writer.writerow(result)
                    handle.flush()
                    os.fsync(handle.fileno())
                    print(f"{index}/{len(rows)} {result['status']} {result['run']} "
                          f"{result['actual_bytes']}/{result['expected_bytes']} {result['error']}", flush=True)
    if not args.environment and len(rows) == 305:
        success = all(r['status'] in ('downloaded', 'already_complete') for r in completed_results)
        if success:
            touched_at = stamp()
            for result in completed_results:
                (args.output / result['relative_path']).touch()
            (args.output / 'touch_complete.txt').write_text(
                f'{touched_at}\t305 FASTQ files touched after complete download\n')
            print(f'Touched all 305 completed FASTQ files at {touched_at}', flush=True)
        else:
            print('At least one download failed; final touch deferred until a complete rerun.', flush=True)


if __name__ == '__main__':
    main()

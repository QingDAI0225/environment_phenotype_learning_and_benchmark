#!/usr/bin/env python3
"""Materialize full-PlusPFP rank reports for frozen depth subsets."""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import gzip
import os
import re
import shutil
from collections import Counter

WORKSPACE = Path(os.environ.get("BENCHMARK_WORKSPACE", "."))
ANALYSES = WORKSPACE / "embedding_results/method_benchmark_data_20260503/analyses"
ROOT = ANALYSES / "taxonomy_training_matched_fullpluspfp_v1"
PER_READ = Path(os.environ.get("ONT_KRAKEN_ROOT", ANALYSES / "ont_kraken2")) / "per_read_output_manifest.tsv"
INPUTS = {"2000": ANALYSES / "ont_read_subsets/subsets_2000.tsv", "low9": ANALYSES / "ont_read_subsets/subsets_nine.tsv"}
READ_ID = re.compile(r"read\d+")
RANKS = ("F", "G", "S")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def taxonomy(report: Path) -> dict[str, dict[str, tuple[str, str]]]:
    ancestors: dict[str, dict[str, tuple[str, str]]] = {}
    stack: list[tuple[int, dict[str, tuple[str, str]]]] = []
    with report.open() as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 6 or fields[3] == "U":
                continue
            indent = len(fields[5]) - len(fields[5].lstrip(" "))
            while stack and stack[-1][0] >= indent:
                stack.pop()
            lineage = dict(stack[-1][1]) if stack else {}
            if fields[3] in RANKS:
                lineage[fields[3]] = (fields[4], fields[5].strip())
            if fields[4] in ancestors:
                raise RuntimeError(f"Duplicate taxid in {report}: {fields[4]}")
            ancestors[fields[4]] = lineage
            stack.append((indent, lineage))
    return ancestors


def classified_reads(path: Path, ancestors: dict) -> list[tuple[str, bool, dict]]:
    reads = []
    seen = set()
    with gzip.open(path, "rt") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 3 or fields[0] not in ("C", "U"):
                raise RuntimeError(f"Invalid Kraken2 classification line: {path}")
            match = READ_ID.search(fields[1])
            if match is None or match.group() in seen:
                raise RuntimeError(f"Missing or duplicate read ID: {path}")
            read_id = match.group()
            seen.add(read_id)
            if fields[0] == "C" and fields[2] not in ancestors:
                raise RuntimeError(f"Assigned taxid absent from report: {fields[2]}")
            reads.append((read_id, fields[0] == "C",
                          ancestors[fields[2]] if fields[0] == "C" else {}))
    if len(reads) != 2000:
        raise RuntimeError(f"Expected 2000 classified 4-kb fragments in {path}, got {len(reads)}")
    return reads


def count_report(reads: list[tuple[str, bool, dict]]) -> str:
    counts = {rank: Counter() for rank in RANKS}
    unclassified = 0
    for _, classified, lineage in reads:
        if not classified:
            unclassified += 1
        for rank, taxon in lineage.items():
            counts[rank][taxon] += 1
    lines = [f"0\t{unclassified}\t{unclassified}\tU\t0\tunclassified\n",
             f"0\t{len(reads) - unclassified}\t0\tR\t1\troot\n"]
    for rank in RANKS:
        for (taxid, name), count in sorted(counts[rank].items(), key=lambda item: int(item[0][0])):
            lines.append(f"0\t{count}\t0\t{rank}\t{taxid}\t{name}\n")
    return "".join(lines)


def write_atomic(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(data)
    os.replace(temporary, path)


def rows(path):
    with path.open(newline='') as f:return list(csv.DictReader(f,delimiter='\t'))


def source(stage):return ROOT/('reports_2000' if stage=='2000' else 'reports_low9')


def shard(stage):
    inp=INPUTS[stage];out=source(stage);(out/'shards').mkdir(parents=True,exist_ok=True)
    current=None;handle=None;counts=defaultdict(int);digests={}
    with inp.open() as f:
        header=f.readline()
        if header.rstrip('\n\r')!='biosample_accession\tchunk_count\treplicate_id\tread_id':raise RuntimeError('Bad subset header')
        for line in f:
            sample=line.split('\t',1)[0]
            if sample!=current:
                if handle:
                    handle.close();digests[current]=digest(out/'shards'/f'{current}.tsv')
                if current and sample<current:raise RuntimeError('Subset manifest not sample-sorted')
                current=sample;handle=(out/'shards'/f'{sample}.tsv').open('w');handle.write(header)
            handle.write(line);counts[sample]+=1
    if handle:handle.close();digests[current]=digest(out/'shards'/f'{current}.tsv')
    if len(counts)!=150:raise RuntimeError(f'Expected 150 samples, found {len(counts)}')
    report={'stage':stage,'input_path':str(inp),'input_sha256':digest(inp),'n_samples':len(counts),
            'n_rows':sum(counts.values()),'shards_sha256':digests,'script_sha256':digest(Path(__file__))}
    (out/'SHARDS_COMPLETE.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    target=out/'sampled_read_id_manifest.tsv'
    if target.exists():
        if digest(target)!=report['input_sha256']:raise RuntimeError('Read subset manifest differs')
    else:shutil.copyfile(inp, target)
    print(json.dumps({'stage':stage,'n_samples':len(counts),'rows':report['n_rows']}))


def parse_simple(path):
    counts=defaultdict(dict);unclass=root=0
    for line in path.open():
        f=line.rstrip('\n').split('\t')
        if len(f)<6:continue
        code=f[3];name=' '.join(f[5].split())
        if code=='U' and name=='unclassified':unclass=int(f[1])
        elif code=='R' and name=='root':root=int(f[1])
        elif code in ('F','G','S') and int(f[1])>0:counts[code][name]=int(f[1])
    return root,unclass,{k:dict(v) for k,v in counts.items()}


def build(stage,index):
    out=source(stage);sh=json.loads((out/'SHARDS_COMPLETE.json').read_text())
    manifest=rows(PER_READ);lookup={r['biosample_accession']:r for r in manifest}
    samples=sorted(lookup)
    if len(samples)!=150:raise RuntimeError('Bad per-read manifest')
    sample=samples[index-1];record=lookup[sample]
    shard_path=out/'shards'/f'{sample}.tsv'
    if digest(shard_path)!=sh['shards_sha256'][sample]:raise RuntimeError('Shard changed')
    classified=Path(record['classification_path']);full_report=Path(record['report_path'])
    if digest(classified)!=record['classification_sha256'] or digest(full_report)!=record['report_sha256']:
        raise RuntimeError('Pinned per-read asset changed')
    full=classified_reads(classified,taxonomy(full_report))
    by_read={r[0]:r for r in full}
    if len(by_read)!=2000:raise RuntimeError('Duplicate full read ID')
    if parse_simple(full_report)!=parse_simple_text(count_report(full)):
        raise RuntimeError(f'Synthetic full-depth rank counts differ from pinned Kraken report: {sample}')
    selected=defaultdict(list)
    for row in rows(shard_path):
        depth=int(row['chunk_count']);rep=int(row['replicate_id']);rid=row['read_id']
        if rid not in by_read:raise RuntimeError(f'Unknown read: {sample}/{rid}')
        selected[(depth,rep)].append(by_read[rid])
    expected_depths={2000} if stage=='2000' else {5,10,20,50,100,300,500,1000,1500}
    if {d for d,_ in selected}!=expected_depths or len(selected)!=10*len(expected_depths):
        raise RuntimeError(f'Missing depth/replicate groups: {sample}')
    hashes={}
    for (depth,rep),reads in sorted(selected.items()):
        if len(reads)!=depth or len({r[0] for r in reads})!=depth:raise RuntimeError('Bad subset read count')
        rel=f'reports/{sample}.k{depth}.r{rep}.report.tsv';path=out/rel
        write_atomic(path,count_report(reads));hashes[rel]=digest(path)
    marker={'sample':sample,'stage':stage,'classification_sha256':record['classification_sha256'],
            'pinned_report_sha256':record['report_sha256'],'subset_shard_sha256':digest(shard_path),
            'report_hashes':hashes,'script_sha256':digest(Path(__file__))}
    (out/'complete').mkdir(exist_ok=True)
    (out/'complete'/f'{sample}.json').write_text(json.dumps(marker,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'sample':sample,'stage':stage,'n_reports':len(hashes)}))


def parse_simple_text(data):
    from io import StringIO
    counts=defaultdict(dict);unclass=root=0
    for line in StringIO(data):
        f=line.rstrip('\n').split('\t');code=f[3];name=' '.join(f[5].split())
        if code=='U' and name=='unclassified':unclass=int(f[1])
        elif code=='R' and name=='root':root=int(f[1])
        elif code in ('F','G','S') and int(f[1])>0:counts[code][name]=int(f[1])
    return root,unclass,{k:dict(v) for k,v in counts.items()}


def finalize(stage):
    out=source(stage);sh=json.loads((out/'SHARDS_COMPLETE.json').read_text())
    markers=sorted((out/'complete').glob('*.json'))
    if len(markers)!=150:raise RuntimeError(f'Only {len(markers)} sample markers')
    total=0
    for p in markers:
        x=json.loads(p.read_text())
        if x['stage']!=stage or x['subset_shard_sha256']!=sh['shards_sha256'][x['sample']]:raise RuntimeError('Bad sample marker')
        for rel,want in x['report_hashes'].items():
            if digest(out/rel)!=want:raise RuntimeError(f'Changed report: {rel}')
        total+=len(x['report_hashes'])
    want=150*(10 if stage=='2000' else 90)
    if total!=want:raise RuntimeError(f'Wrong report count: {total}/{want}')
    result={'stage':stage,'n_samples':150,'n_reports':total,'subset_manifest_sha256':sh['input_sha256'],
            'per_read_manifest_sha256':digest(PER_READ),'shards_complete_sha256':digest(out/'SHARDS_COMPLETE.json'),
            'source_sha256':digest(Path(__file__)),'full_depth_rank_parity_each_sample':True}
    (out/'REPORTS_COMPLETE.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(result))


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=INPUTS,required=True)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--shard',action='store_true');g.add_argument('--sample-index',type=int,choices=range(1,151));g.add_argument('--finalize',action='store_true')
    a=p.parse_args()
    if a.shard:shard(a.stage)
    elif a.sample_index:build(a.stage,a.sample_index)
    else:finalize(a.stage)

if __name__=='__main__':main()

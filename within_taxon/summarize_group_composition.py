#!/usr/bin/env python3
"""Summarize descendant species and overlap for the frozen 29-group read pool."""
from __future__ import annotations
import csv, gzip, hashlib, json, re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[3]
PLAN=PROJECT/'embedding_results/method_benchmark_data_20260503/analyses/within_kraken_taxon_project_nested_v1'
CLASS=PROJECT/'embedding_results/method_benchmark_data_20260503/analyses/core_kraken2_per_read_frag4000_shift0_fullpluspfp_20260226_v1/classifications'
TREE=PROJECT/'reference/kraken2/k2_pluspfp_full_20260226/ktaxonomy.tsv'
OUTPUT=PROJECT/'manuscript/tables/within_taxon_group_composition_current.tsv'
META_OUTPUT=PROJECT/'manuscript/tables/within_taxon_group_metadata_current.tsv'
AUDIT=PROJECT/'manuscript/tables/within_taxon_group_composition_current.json'

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f,delimiter='\t'))
def write(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)

def main():
 pool=read(PLAN/'candidate_read_pool.tsv');plan=read(PLAN/'depth_plan.tsv')
 wanted=defaultdict(set)
 groups=defaultdict(set)
 for r in pool:
  sample,readid=r['biosample_accession'],r['read_id']
  wanted[sample].add(readid);groups[(r['cohort'],r['taxid'])].add((sample,readid))
 if len(groups)!=29:raise RuntimeError(f'Expected 29 groups, got {len(groups)}')
 parents={};ranks={};names={}
 with TREE.open() as f:
  for line in f:
   x=[v.strip() for v in line.split('|')]
   if len(x)<5:continue
   tax=int(x[0]);parents[tax]=int(x[1]);ranks[tax]=x[2];names[tax]=x[4]
 assignments={}
 pattern=re.compile(r'\|(read\d{6})\|')
 classification_sha={}
 for sample,ids in sorted(wanted.items()):
  path=CLASS/f'{sample}.kraken.tsv.gz'
  if not path.exists():raise FileNotFoundError(path)
  classification_sha[sample]=sha(path)
  with gzip.open(path,'rt') as f:
   for line in f:
    fields=line.rstrip('\n').split('\t',4)
    if len(fields)<3:continue
    m=pattern.search(fields[1])
    if m and m.group(1) in ids:
     key=(sample,m.group(1))
     if key in assignments:raise RuntimeError(f'Duplicate Kraken read: {key}')
     assignments[key]=int(fields[2])
 if set(assignments)!=set.union(*groups.values()):
  raise RuntimeError('Candidate reads lack exact Kraken assignment')
 cache={}
 def species(tax):
  if tax in cache:return cache[tax]
  original=tax;seen=set()
  while tax in parents and tax not in seen:
   seen.add(tax)
   if ranks[tax]=='S':cache[original]=tax;return tax
   if parents[tax]==tax:break
   tax=parents[tax]
  cache[original]=None;return None
 rows=[]
 for p in plan:
  key=(p['cohort'],p['taxid']);reads=groups[key]
  observed=Counter(assignments[x] for x in reads)
  resolved=Counter(species(t) for t,n in observed.items() if species(t) is not None for _ in range(n))
  top=resolved.most_common(5)
  rows.append({
   'cohort':p['cohort'],'taxid':p['taxid'],'taxon_name':p['taxon_name'],'conditioning':p['mode'],
   'n_candidate_reads':len(reads),'n_species_resolved_reads':sum(resolved.values()),
   'n_distinct_species_taxids':len(resolved),
   'top_species_taxids':'; '.join(f'{t}:{n}' for t,n in top),
   'top_species_names':'; '.join(f'{names[t]} ({n})' for t,n in top),
   'n_genus_or_higher_assignments':len(reads)-sum(resolved.values())})
 rows.sort(key=lambda x:(x['conditioning'],x['taxon_name']))
 write(OUTPUT,rows)
 outer=read(PLAN/'outer_plan.tsv')
 split_counts=defaultdict(lambda:{'reads':0,'samples':set(),'projects':set()})
 for r in outer:
  key=(r['cohort'],r['taxid'],r['split'],r['role'])
  bucket=split_counts[key];bucket['reads']+=1;bucket['samples'].add(r['biosample_accession']);bucket['projects'].add(r['source_bioproject_accession'])
 meta=[]
 for p in plan:
  key=(p['cohort'],p['taxid']);splits=sorted({x[2] for x in split_counts if x[:2]==key})
  x=groups[key]
  row={'cohort':p['cohort'],'taxid':p['taxid'],'taxon_name':p['taxon_name'],'conditioning':p['mode'],
       'environments':p['environments'],'n_environments':p['n_environments'],
       'train_reads_per_environment':p['train_reads_per_environment'],
       'test_reads_per_environment':p['test_reads_per_environment'],
       'n_outer_splits':len(splits),'n_candidate_reads':len(x),
       'n_candidate_biosamples':len({sample for sample,_ in x}),
       'n_candidate_bioprojects':len({r['source_bioproject_accession'] for r in pool if (r['cohort'],r['taxid'])==key})}
  for role in ('train','test'):
   values=[split_counts[(key[0],key[1],split,role)] for split in splits]
   counts=[v['reads'] for v in values]
   expected=int(p['n_environments'])*int(p[f'{role}_reads_per_environment'])
   if set(counts)!={expected}:raise RuntimeError(f'Unbalanced outer read plan: {key} {role} {counts}')
   row[f'{role}_reads_per_outer_split']=expected
   for unit,name in (('samples','biosamples'),('projects','bioprojects')):
    nums=[len(v[unit]) for v in values]
    row[f'{role}_{name}_min']=min(nums);row[f'{role}_{name}_max']=max(nums)
  meta.append(row)
 meta.sort(key=lambda x:(x['conditioning'],x['taxon_name']))
 write(META_OUTPUT,meta)
 sample_project={r['biosample_accession']:r['source_bioproject_accession'] for r in pool}
 group_samples={key:{sample for sample,_ in reads} for key,reads in groups.items()}
 group_projects={key:{sample_project[sample] for sample in samples} for key,samples in group_samples.items()}
 pair_overlap=[]
 for a,b in combinations(sorted(groups),2):
  shared_reads=len(groups[a]&groups[b])
  shared_samples=len(group_samples[a]&group_samples[b])
  shared_projects=len(group_projects[a]&group_projects[b])
  if shared_reads or shared_samples or shared_projects:
   pair_overlap.append({'group_a':f'{a[0]}:{a[1]}','group_b':f'{b[0]}:{b[1]}',
                        'shared_reads':shared_reads,'shared_biosamples':shared_samples,
                        'shared_bioprojects':shared_projects})
 audit={
  'n_groups':len(groups),'n_candidate_pool_rows':len(pool),
  'n_unique_candidate_reads':len(assignments),'n_group_pairs':len(groups)*(len(groups)-1)//2,
  'n_pairs_with_shared_reads':sum(x['shared_reads']>0 for x in pair_overlap),
  'n_pairs_with_shared_biosamples':sum(x['shared_biosamples']>0 for x in pair_overlap),
  'n_pairs_with_shared_bioprojects':sum(x['shared_bioprojects']>0 for x in pair_overlap),
  'max_shared_reads_between_pair':max((x['shared_reads'] for x in pair_overlap),default=0),
  'max_shared_biosamples_between_pair':max((x['shared_biosamples'] for x in pair_overlap),default=0),
  'max_shared_bioprojects_between_pair':max((x['shared_bioprojects'] for x in pair_overlap),default=0),
  'pair_overlap':pair_overlap,
  'input_sha256':{'candidate_read_pool':sha(PLAN/'candidate_read_pool.tsv'),'depth_plan':sha(PLAN/'depth_plan.tsv'),'taxonomy_tree':sha(TREE),'classification_files':classification_sha},
  'table_sha256':sha(OUTPUT),'metadata_table_sha256':sha(META_OUTPUT),
  'script_sha256':sha(Path(__file__)),
  'species_definition':'nearest ancestor of the assigned Kraken2 taxid with rank S; reads assigned only at genus or above are unresolved to species',
 }
 AUDIT.write_text(json.dumps(audit,indent=2,sort_keys=True)+'\n')
 print(json.dumps({k:v for k,v in audit.items() if k not in ('input_sha256','pair_overlap')},indent=2))

if __name__=='__main__':main()

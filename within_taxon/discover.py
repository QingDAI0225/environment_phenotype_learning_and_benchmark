"""Identify bacterial family/genus/species exact-taxid groups with nested plans."""
from collections import Counter,defaultdict
import gzip,re,json
from run import ROOT,BASE,HERE,OUT,CLEAN,read,write,sha
import planner,joint

def main():
 destination=OUT/'discovery';destination.mkdir(parents=True,exist_ok=True)
 namespaces={r['taxid']:r['cohort'] for r in read(HERE/'inputs/sampling_namespaces.tsv')}
 nodes={}
 for line in (ROOT/'reference/kraken2/k2_pluspfp_full_20260226/ktaxonomy.tsv').open():
  tid,parent,rank,depth,name=[v.strip() for v in line.split('|',4)];nodes[tid]=(parent,rank,name)
 def bacterial(t):
  while t in nodes:
   if t=='2':return True
   parent=nodes[t][0]
   if parent==t:break
   t=parent
  return False
 pool=defaultdict(list);files={};metadata=read(CLEAN/'metadata/core_samples.tsv');mapping={r['source_bioproject_accession']:r['environment'] for r in metadata};rx=re.compile(r'read(\d{6})')
 for sample in metadata:
  sid=sample['biosample_accession'];path=BASE/'core_kraken2_per_read_pinned_20260226_replay_v1/classifications'/f'{sid}.kraken.tsv.gz';files[str(path.relative_to(ROOT))]=sha(path)
  with gzip.open(path,'rt') as f:
   for line in f:
    x=line.rstrip('\n').split('\t');tid=x[2]
    if x[0]!='C' or nodes[tid][1] not in {'F','G','S'} or not bacterial(tid):continue
    if tid not in namespaces:raise RuntimeError(f'Taxid missing from frozen sampling namespaces: {tid}')
    pool[tid].append(dict(taxid=tid,taxon_name=nodes[tid][2],cohort=namespaces[tid],environment=sample['environment'],source_bioproject_accession=sample['source_bioproject_accession'],biosample_accession=sid,read_id='read'+rx.search(x[1]).group(1)))
 def possible(rows):
  counts=defaultdict(lambda:defaultdict(Counter))
  for r in rows:counts[r['environment']][r['source_bioproject_accession']][r['biosample_accession']]+=1
  n=0
  for projects in counts.values():
   cap={p:min(45,sum(min(15,v) for v in ss.values())) for p,ss in projects.items()}
   n+=sum(v>=5 and sum(w for q,w in cap.items() if q!=p)>=10 for p,v in cap.items())>=3
  return n>=3
 candidates=[];selected=[]
 for tid,rows in sorted(pool.items(),key=lambda x:int(x[0])):
  if not possible(rows):continue
  cohort=namespaces[tid];plan=joint.make_plan(rows,mapping,[(cohort,tid)])
  rec=dict(taxid=tid,taxon_name=nodes[tid][2],rank=nodes[tid][1],cohort=cohort,n_exact_reads=len(rows),n_biosamples=len({r['biosample_accession'] for r in rows}),n_projects=len({r['source_bioproject_accession'] for r in rows}),nested_feasible=bool(plan))
  candidates.append(rec)
  if plan:
   p=plan[cohort,tid];selected.append({k:v for k,v in rec.items() if k!='nested_feasible'}|dict(environments=','.join(p['labels']),n_environments=len(p['labels']),train_reads_per_environment=p['train_n'],test_reads_per_environment=p['test_n'],n_outer_splits=len(p['splits'])))
 write(destination/'candidate_feasibility.tsv',candidates);write(destination/'groups.tsv',selected)
 frozen={r['taxid']:r for r in read(HERE/'inputs/groups.tsv')}
 assert {r['taxid'] for r in selected}==set(frozen),'Selected taxids differ from frozen inputs'
 for r in selected:
  assert all(str(v)==frozen[r['taxid']][k] for k,v in r.items()),f'Discovery differs for {r["taxid"]}'
 (destination/'DISCOVERY_AUDIT.json').write_text(json.dumps(dict(complete=True,n_groups=len(selected),input_sha256=files,namespaces_sha256=sha(HERE/'inputs/sampling_namespaces.tsv'),selection='Bacterial family/genus/species direct assignments; at least three environments with three feasible outer project options each and two inner splits; first feasible depth pair',matches_frozen_groups=True),indent=2)+'\n')
 print(json.dumps({'complete':True,'n_groups':len(selected),'matches_frozen_groups':True}))

if __name__=='__main__':main()

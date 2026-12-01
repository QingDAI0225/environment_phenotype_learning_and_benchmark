"""Exact-assignment analysis; nested project-held-out Evo2 and TNF probes."""
from pathlib import Path
import sys, csv, json, gzip, re, hashlib, time, platform, argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import os
PACKAGE=Path(__file__).resolve().parents[1]
ROOT=Path(os.environ.get('BENCHMARK_WORKSPACE',os.environ.get('PROJECT_ROOT',str(PACKAGE.parents[1]))))
HERE=Path(__file__).resolve().parent
BASE=ROOT/'embedding_results/method_benchmark_data_20260503/analyses'
OUT=Path(os.environ.get('WITHIN_TAXON_WORK',str(BASE/'within_exact_taxid_project_nested')))
KRAKEN=Path(os.environ.get("ONT_KRAKEN_ROOT", BASE / "ont_kraken2"))
CLEAN=PACKAGE
SOURCE=HERE
import joint
fit=joint.fit_code
N_PERM=5000

def read(p):
 with Path(p).open() as f:return list(csv.DictReader(f,delimiter='\t'))
def write(p,rs):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]),delimiter='\t');w.writeheader();w.writerows(rs)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
def dump(p,obj):Path(p).write_text(json.dumps(obj,indent=2)+'\n')
def inputs():
 pool=read(OUT/'candidate_read_pool.tsv'); groups=read(OUT/'groups.tsv')
 meta=read(CLEAN/'metadata/core_samples.tsv')
 mapping={r['source_bioproject_accession']:r['environment'] for r in meta}
 assert len(mapping)==40
 return pool,groups,mapping,[(r['cohort'],r['taxid']) for r in groups]

def prepare():
 OUT.mkdir(parents=True,exist_ok=True)
 if (OUT/'PREPARE_COMPLETE.json').exists():return
 groups=read(HERE/'inputs/groups.tsv')
 ids={g['taxid']:g for g in groups};pool=[];sources={};rx=re.compile(r'read(\d{6})')
 for m in read(CLEAN/'metadata/core_samples.tsv'):
  sid=m['biosample_accession'];p=KRAKEN/'classifications'/f'{sid}.kraken.tsv.gz'
  sources[str(p)]=sha(p)
  with gzip.open(p,'rt') as f:
   for line in f:
    x=line.rstrip('\n').split('\t')
    if x[0]!='C' or x[2] not in ids:continue
    g=ids[x[2]]
    pool.append(dict(cohort=g['cohort'],taxid=x[2],taxon_name=g['taxon_name'],mode='exact_taxid',environment=m['environment'],source_bioproject_accession=m['source_bioproject_accession'],biosample_accession=sid,read_id='read'+rx.search(x[1]).group(1),feature_row=len(pool)))
 assert len({(r['biosample_accession'],r['read_id']) for r in pool})==len(pool)
 assert Counter(r['taxid'] for r in pool)=={g['taxid']:int(g['n_exact_reads']) for g in groups}
 write(OUT/'candidate_read_pool.tsv',pool)
 import features as mod
 path=HERE/'features.py'
 wanted={(r['biosample_accession'],r['read_id']):r['feature_row'] for r in pool}
 assets={}
 manifest=Path(os.environ.get('ASSET_MANIFEST', BASE/'environment_attention_optuna_expanded56_v2/embedding/embedding_asset_manifest.tsv'))
 for r in read(manifest):
  match=rx.search(Path(r['embedding_path']).name)
  if match:
   key=r['biosample_accession'],'read'+match.group(1)
   if key in wanted:
    assert key not in assets;assets[key]=r
 assert assets.keys()==wanted.keys()
 evo=np.zeros((len(pool),4096),dtype=np.float32);tnf=np.zeros((len(pool),136),dtype=np.float32)
 feature_sources=[]
 for sid in sorted({k[0] for k in wanted}):
  fasta=Path(os.environ.get('SOURCE_FASTAS',ROOT/'ont_fastas'))/f'{sid}.fasta';sources[str(fasta)]=sha(fasta)
  seqs={};rid=None;pieces=[]
  def store():
   if rid is not None and (sid,rid) in wanted:seqs[rid]=''.join(pieces)
  with fasta.open() as f:
   for line in f:
    if line.startswith('>'):
     store();rid='read'+rx.search(line).group(1);pieces=[]
    else:pieces.append(line.strip())
   store()
  for rid,seq in seqs.items():
   assert len(seq)==4000
   key=sid,rid;i=wanted[key];asset=assets[key];p=Path(asset['embedding_path'])
   assert sha(p)==asset['sha256']
   v=np.asarray(np.load(p),dtype=np.float32).reshape(-1)
   assert v.shape==(4096,) and np.isfinite(v).all() and np.linalg.norm(v)>0
   evo[i]=v/np.linalg.norm(v);tnf[i]=mod.tnf(seq)
   feature_sources.append(dict(feature_row=i,biosample_accession=sid,read_id=rid,embedding_sha256=asset['sha256'],sequence_sha256=hashlib.sha256(seq.encode()).hexdigest()))
  print('features',sid,len(seqs),flush=True)
 assert len(feature_sources)==len(pool) and np.all(np.linalg.norm(evo,axis=1)>.99)
 np.save(OUT/'evo2_l2.npy',evo);np.save(OUT/'tnf_canonical_4mer.npy',tnf)
 write(OUT/'feature_sources.tsv',feature_sources)
 pool,groups,mapping,keys=inputs();plan=joint.make_plan(pool,mapping,keys,require_all=False)
 for g in groups:
  p=plan[g['cohort'],g['taxid']]
  assert (p['train_n'],p['test_n'],len(p['splits']),','.join(p['labels']))==(int(g['train_reads_per_environment']),int(g['test_reads_per_environment']),int(g['n_outer_splits']),g['environments'])
 dump(OUT/'PROTOCOL.json',dict(n_taxa=9,n_permutations=N_PERM,selection='All bacterial family/genus/species exact-taxid groups passing the nested planner',classification='Kraken2 PlusPFP 2026-02-26; direct taxid assignments',C_grid=fit.C_GRID,max_iter=fit.MAX_ITER,optimizer_tolerance=1e-4,precision_retry='On a convergence warning, retry identical standardized values in float64 with unchanged objective, C and tolerance',seed=joint.SEED,acceptance='Only all-nine nested-plan feasibility; identical planner for observed and permuted maps; no feature or outcome screening',permutation='One BioProject-label map shared across all groups, preserving global project-label counts; rebuild and retune each plan',primary='Unweighted mean across taxa of mean outer-fold balanced accuracy minus 1/K',source_sha256={p.name:sha(p) for p in [HERE/'planner.py',HERE/'probe.py',HERE/'joint.py',path]},input_sources=sources))
 dump(OUT/'PREPARE_COMPLETE.json',dict(complete=True,n_reads=len(pool),outputs={n:sha(OUT/n) for n in ['groups.tsv','candidate_read_pool.tsv','feature_sources.tsv','evo2_l2.npy','tnf_canonical_4mer.npy','PROTOCOL.json']}))

_POOL=None;_KEYS=None
def init_plan(pool,keys):
 global _POOL,_KEYS
 _POOL,_KEYS=pool,keys
def feasible(item):
 i,m=item
 return i,m,joint.make_plan(_POOL,m,_KEYS) is not None

def maps(nworkers):
 pool,groups,original,keys=inputs()
 if (OUT/'MAPS_COMPLETE.json').exists():return
 projects=sorted(original);labels=np.array([original[p] for p in projects]);rng=np.random.default_rng(joint.SEED)
 accepted=[];seen={tuple(labels)};rejected=0;attempts=0
 with ProcessPoolExecutor(nworkers,initializer=init_plan,initargs=(pool,keys)) as ex:
  while len(accepted)<N_PERM:
   batch=[]
   while len(batch)<max(8,nworkers*4):
    values=tuple(rng.permutation(labels))
    if values in seen:continue
    seen.add(values);attempts+=1;batch.append((attempts,dict(zip(projects,values))))
   for proposal,m,ok in ex.map(feasible,batch):
    if ok:accepted.append(dict(permutation=len(accepted)+1,proposal=proposal,mapping=m))
    else:rejected+=1
    if len(accepted)==N_PERM:break
   dump(OUT/'maps_progress.json',dict(accepted=len(accepted),rejected=rejected,proposals_generated=attempts))
   dump(OUT/'maps_checkpoint.json',accepted)
   print('maps',len(accepted),rejected,flush=True)
 dump(OUT/'maps.json',accepted)
 dump(OUT/'MAPS_COMPLETE.json',dict(complete=True,n_permutations=N_PERM,n_rejected=rejected,maps_sha256=sha(OUT/'maps.json'),seed=joint.SEED,project_counts=dict(Counter(original.values()))))

def run_unit(permutation,rep):
 t0=time.time();pool,groups,original,keys=inputs();fit.FIT_DIAGNOSTICS.clear()
 dest=Path(__import__('os').environ.get('WITHIN_TAXON_FIT_ROOT',str(OUT/'units')))/rep/f'{permutation:04d}';dest.mkdir(parents=True,exist_ok=True)
 if (dest/'COMPLETE.json').exists():return
 if permutation==0:mapping=original
 else:
  maps=json.loads((OUT/'maps.json').read_text());mapping=maps[permutation-1]['mapping']
 assert Counter(mapping.values())==Counter(original.values())
 plan=joint.make_plan(pool,mapping,keys,require_all=False)
 matrix=np.load(OUT/('evo2_l2.npy' if rep=='evo2' else 'tnf_canonical_4mer.npy'),mmap_mode='r')
 scores=[];predictions=[];trials=[];warnings=0;coverage=[]
 for g in groups:
  cohort,tid=g['cohort'],g['taxid'];p=plan[cohort,tid];folds=[]
  for split,(outer,inner) in enumerate(p['splits'],1):
   fit.FIT_CONTEXT=dict(taxid=tid,split=split,representation=rep,permutation=permutation,stage='inner_search')
   c,cs,wi=fit.tune(matrix,inner,p['labels'],f'{cohort}|{tid}|{split}|{rep}')
   fit.FIT_CONTEXT['stage']='outer_refit'
   pred,probs,wo=fit.fit_predict(matrix,outer['train'],outer['test'],c,p['labels']);warnings+=wi+wo
   ba,f1=fit.score(outer['test'],pred,p['labels']);folds.append((ba,f1))
   coverage.append(dict(permutation=permutation,taxid=tid,split=split,environments=','.join(p['labels']),n_environments=len(p['labels']),train_n=p['train_n'],test_n=p['test_n'],train_reads=len(outer['train']),test_reads=len(outer['test']),train_projects=len({r['source_bioproject_accession'] for r in outer['train']}),test_projects=len({r['source_bioproject_accession'] for r in outer['test']}),selected_C=c))
   if permutation==0:
    trials.extend(dict(taxid=tid,split=split,**r) for r in cs)
    predictions.extend(dict(r,split=split,predicted=str(y),probabilities=json.dumps(list(map(float,pr)))) for r,y,pr in zip(outer['test'],pred,probs))
  ba,f1=np.mean(folds,axis=0);chance=1/len(p['labels'])
  scores.append(dict(permutation=permutation,representation=rep,cohort=cohort,taxid=tid,taxon_name=g['taxon_name'],rank=g['rank'],n_environments=len(p['labels']),environments=','.join(p['labels']),train_n=p['train_n'],test_n=p['test_n'],n_outer_splits=len(folds),balanced_accuracy=float(ba),macro_f1=float(f1),chance=chance,improvement=float(ba-chance),normalized_improvement=float((ba-chance)/(1-chance))))
 write(dest/'taxon_scores.tsv',scores);write(dest/'coverage.tsv',coverage)
 if predictions:write(dest/'predictions.tsv',predictions);write(dest/'tuning.tsv',trials)
 dump(dest/'optimization_diagnostics.json',fit.FIT_DIAGNOSTICS)
 import sklearn
 cpuinfo = Path('/proc/cpuinfo')
 cpu = next((line.split(':', 1)[1].strip() for line in cpuinfo.read_text().splitlines()
             if line.startswith('model name')), 'unknown') if cpuinfo.is_file() else platform.processor()
 dump(dest/'COMPLETE.json',dict(complete=True,permutation=permutation,representation=rep,n_taxa=len(scores),convergence_warnings=warnings,iteration_limit=fit.MAX_ITER,optimization_fits=len(fit.FIT_DIAGNOSTICS),float64_retries=sum(len(d['attempts'])>1 for d in fit.FIT_DIAGNOSTICS),max_iterations_used=max(max(d['n_iter']) for d in fit.FIT_DIAGNOSTICS),optimization_diagnostics_sha256=sha(dest/'optimization_diagnostics.json'),seconds=time.time()-t0,hostname=platform.node(),cpu_model=cpu,python=sys.version,numpy=np.__version__,sklearn=sklearn.__version__,protocol_sha256=sha(OUT/'PROTOCOL.json'),script_sha256=sha(__file__),outputs={n:sha(dest/n) for n in ['taxon_scores.tsv','coverage.tsv']}))
 print(rep,permutation,'seconds',round(time.time()-t0,2),'mean',np.mean([r['improvement'] for r in scores]),flush=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','maps','fit']);ap.add_argument('--workers',type=int,default=4);ap.add_argument('--permutation',type=int,default=0);ap.add_argument('--representation',choices=['evo2','tnf'],default='evo2');a=ap.parse_args()
 if a.mode=='prepare':prepare()
 elif a.mode=='maps':maps(a.workers)
 else:run_unit(a.permutation,a.representation)

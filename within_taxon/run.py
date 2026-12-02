"""Exact-assignment analysis; nested project-held-out Evo2 and TNF probes."""
from io import BytesIO
from pathlib import Path
import sys, csv, json, gzip, re, hashlib, time, platform, argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import os
import fcntl
from contextlib import contextmanager
PACKAGE=Path(__file__).resolve().parents[1]
ROOT=Path(os.environ.get('BENCHMARK_WORKSPACE',os.environ.get('PROJECT_ROOT',str(PACKAGE.parents[1]))))
HERE=Path(__file__).resolve().parent
BASE=ROOT/'embedding_results/method_benchmark_data_20260503/analyses'
OUT=Path(os.environ.get('WITHIN_TAXON_WORK',str(BASE/'within_exact_taxid_project_nested')))
FIT_ROOT=Path(os.environ.get('WITHIN_TAXON_FIT_ROOT',OUT/'units'))
KRAKEN=Path(os.environ.get("ONT_KRAKEN_ROOT", BASE / "ont_kraken2"))
CLEAN=PACKAGE
SOURCE=HERE
import joint
fit=joint.fit_code
N_PERM=5000
FEATURE_MATRICES={'evo2':'evo2_l2.npy','tnf':'tnf_canonical_4mer.npy'}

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
def digest(value):
 return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def embedding_bytes(asset):
 data=Path(asset['embedding_path']).read_bytes()
 if hashlib.sha256(data).hexdigest()!=asset['sha256']:
  raise ValueError(f"Embedding checksum differs from manifest: {asset['embedding_path']}")
 return data

@contextmanager
def directory_lock(directory, exclusive=False):
 fd=os.open(directory,os.O_RDONLY)
 try:
  fcntl.flock(fd,fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
  yield
 finally:
  os.close(fd)

def dump(p,obj):
 p=Path(p)
 tmp=p.with_name(f'.{p.name}.{os.getpid()}.tmp')
 try:
  tmp.write_text(json.dumps(obj,indent=2)+'\n')
  tmp.replace(p)
 finally:
  tmp.unlink(missing_ok=True)

def completed_outputs(marker, fields, required, *, checksum_fields=(), present=()):
    try:
        record = json.loads(marker.read_text())
        if not isinstance(record, dict) or record.get('complete') is not True:
            return False
        if any(record.get(key) != value for key, value in fields.items()):
            return False
        hashes = dict(record.get('outputs', {}))
        for name, key in checksum_fields:
            if key in record:
                hashes[name] = record[key]
        return (set(required) <= hashes.keys()
                and all((marker.parent / name).stat().st_size > 0 for name in present)
                and all(sha(marker.parent / name) == digest for name, digest in hashes.items()))
    except (FileNotFoundError, IsADirectoryError, ValueError, TypeError):
        return False
def inputs():
 pool=read(OUT/'candidate_read_pool.tsv'); groups=read(OUT/'groups.tsv')
 meta=read(CLEAN/'metadata/core_samples.tsv')
 mapping={r['source_bioproject_accession']:r['environment'] for r in meta}
 assert len(mapping)==40
 return pool,groups,mapping,[(r['cohort'],r['taxid']) for r in groups]

def prepare():
 try:
  _prepare()
 except Exception:
  (OUT/'PREPARE_COMPLETE.json').unlink(missing_ok=True)
  raise

def _prepare():
 OUT.mkdir(parents=True,exist_ok=True)
 marker=OUT/'PREPARE_COMPLETE.json'
 required=['groups.tsv','candidate_read_pool.tsv','feature_sources.tsv','evo2_l2.npy','tnf_canonical_4mer.npy','PROTOCOL.json']
 groups=read(HERE/'inputs/groups.tsv')
 manifest=Path(os.environ.get('ASSET_MANIFEST', BASE/'ont_full_depth/embedding/embedding_asset_manifest.tsv'))
 metadata=CLEAN/'metadata/core_samples.tsv'
 sources={str(p):sha(p) for p in (metadata,HERE/'inputs/groups.tsv',manifest)}
 code={name:sha(HERE/name) for name in ('planner.py','probe.py','joint.py','features.py','run.py')}
 ids={g['taxid']:g for g in groups};pool=[];rx=re.compile(r'read(\d{6})')
 for m in read(metadata):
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
 import features as mod
 wanted={(r['biosample_accession'],r['read_id']):r['feature_row'] for r in pool}
 assets={}
 for r in read(manifest):
  match=rx.search(Path(r['embedding_path']).name)
  if match:
   key=r['biosample_accession'],'read'+match.group(1)
   if key in wanted:
    assert key not in assets;assets[key]=r
 if assets.keys()!=wanted.keys():
  raise ValueError(f'Embedding manifest is missing {len(wanted.keys()-assets.keys())} selected reads: {manifest}')
 fastas={sid:Path(os.environ.get('SOURCE_FASTAS',ROOT/'ont_fastas'))/f'{sid}.fasta'
         for sid in sorted({k[0] for k in wanted})}
 sources.update({str(p):sha(p) for p in fastas.values()})
 identity=dict(input_sha256=digest([sources,code,N_PERM,joint.SEED]),metadata_sha256=sources[str(metadata)])
 if completed_outputs(marker,identity,required):
  for asset in assets.values():embedding_bytes(asset)
  return
 marker.unlink(missing_ok=True)
 write(OUT/'groups.tsv',groups);write(OUT/'candidate_read_pool.tsv',pool)
 evo=np.zeros((len(pool),4096),dtype=np.float32);tnf=np.zeros((len(pool),136),dtype=np.float32)
 feature_sources=[]
 for sid,fasta in fastas.items():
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
   key=sid,rid;i=wanted[key];asset=assets[key]
   v=np.asarray(np.load(BytesIO(embedding_bytes(asset))),dtype=np.float32).reshape(-1)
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
 dump(OUT/'PROTOCOL.json',dict(n_taxa=9,n_permutations=N_PERM,selection='All bacterial family/genus/species exact-taxid groups passing the nested planner',classification='Kraken2 PlusPFP 2026-02-26; direct taxid assignments',C_grid=fit.C_GRID,max_iter=fit.MAX_ITER,optimizer_tolerance=1e-4,precision_retry='On a convergence warning, retry identical standardized values in float64 with unchanged objective, C and tolerance',seed=joint.SEED,acceptance='Only all-nine nested-plan feasibility; identical planner for observed and permuted maps; no feature or outcome screening',permutation='One BioProject-label map shared across all groups, preserving global project-label counts; rebuild and retune each plan',primary='Unweighted mean across taxa of mean outer-fold balanced accuracy minus 1/K',source_sha256=code,input_sources=sources,**identity))
 dump(marker,dict(complete=True,n_reads=len(pool),outputs={n:sha(OUT/n) for n in required},**identity))

_POOL=None;_KEYS=None
def init_plan(pool,keys):
 global _POOL,_KEYS
 _POOL,_KEYS=pool,keys
def feasible(item):
 i,m=item
 return i,m,joint.make_plan(_POOL,m,_KEYS) is not None

def map_settings(original):
 evidence=[original,*(sha(OUT/n) for n in ('candidate_read_pool.tsv','groups.tsv')),
           *(sha(HERE/n) for n in ('planner.py','joint.py'))]
 return dict(seed=joint.SEED,n_permutations=N_PERM,project_counts=dict(Counter(original.values())),
             plan_inputs_sha256=digest(evidence))

def load_maps(original):
 audit=json.loads((OUT/'MAPS_COMPLETE.json').read_text())
 raw=(OUT/'maps.json').read_bytes()
 if (audit.get('complete') is not True or any(audit.get(k)!=v for k,v in map_settings(original).items())
     or audit.get('maps_sha256')!=hashlib.sha256(raw).hexdigest()):
  raise ValueError('Project-label maps do not match the current planning inputs. Run the maps step.')
 entries=json.loads(raw)
 if len(entries)!=N_PERM:raise ValueError('Incorrect number of project-label maps')
 return entries,audit

def project_labels(entries,index,original):
 if index==0:return original
 if not 1<=index<=len(entries):raise ValueError(f'Permutation index out of range: {index}')
 entry=entries[index-1];mapping=entry['mapping']
 if (entry['permutation']!=index or mapping.keys()!=original.keys()
     or Counter(mapping.values())!=Counter(original.values()) or mapping==original):
  raise ValueError(f'Invalid project-label map at permutation {index}')
 return mapping

def prepared_protocol():
 protocol=OUT/'PROTOCOL.json';receipt=json.loads((OUT/'PREPARE_COMPLETE.json').read_text())
 checksum=sha(protocol);record=json.loads(protocol.read_text());outputs=receipt.get('outputs',{})
 if (receipt.get('complete') is not True or not receipt.get('input_sha256')
     or receipt['input_sha256']!=record.get('input_sha256') or outputs.get('PROTOCOL.json')!=checksum
     or record.get('metadata_sha256')!=sha(CLEAN/'metadata/core_samples.tsv')
     or any(outputs.get(n)!=sha(OUT/n) for n in ('groups.tsv','candidate_read_pool.tsv'))
     or any(sha(HERE/n)!=h for n,h in record['source_sha256'].items())):
  raise ValueError('Prepared inputs could not be verified. Run the prepare step.')
 return checksum

def maps(nworkers):
 prepared_protocol()
 pool,groups,original,keys=inputs()
 marker=OUT/'MAPS_COMPLETE.json'
 settings=map_settings(original)
 if completed_outputs(marker,settings,
                      ['maps.json'],checksum_fields=[('maps.json','maps_sha256')]):return
 marker.unlink(missing_ok=True)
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
 dump(OUT/'MAPS_COMPLETE.json',dict(complete=True,n_rejected=rejected,maps_sha256=sha(OUT/'maps.json'),**settings))

def run_unit(permutation,rep):
 run_units([permutation],rep)

def run_units(permutations,rep):
 with directory_lock(OUT):
  protocol=prepared_protocol()
  pool,groups,original,keys=inputs()
  permutations=tuple(permutations)
  entries=load_maps(original)[0] if any(permutations) else []
  filename=FEATURE_MATRICES[rep]
  prepared=json.loads((OUT/'PREPARE_COMPLETE.json').read_text())
  data=(OUT/filename).read_bytes()
  matrix_sha256=hashlib.sha256(data).hexdigest()
  if matrix_sha256!=prepared['outputs'].get(filename):
   raise ValueError(f'Prepared feature matrix checksum differs: {filename}. Run the prepare step.')
  with BytesIO(data) as source:
   del data
   matrix=np.load(source,allow_pickle=False)
  matrix.setflags(write=False)
  for permutation in permutations:
   mapping=project_labels(entries,permutation,original)
   dest=FIT_ROOT/rep/f'{permutation:04d}'
   dest.mkdir(parents=True,exist_ok=True)
   identity=dict(permutation=permutation,representation=rep,n_taxa=len(groups),protocol_sha256=protocol,
                 project_labels_sha256=digest(mapping),feature_matrix_sha256=matrix_sha256,convergence_warnings=0)
   with directory_lock(dest,exclusive=True):
    _fit_unit(dest,identity,pool,groups,keys,mapping,matrix)

def _fit_unit(dest,identity,pool,groups,keys,mapping,matrix):
 permutation=identity['permutation'];rep=identity['representation']
 t0=time.time();fit.FIT_DIAGNOSTICS.clear()
 marker=dest/'COMPLETE.json'
 observed=['predictions.tsv','tuning.tsv'] if permutation==0 else []
 if completed_outputs(marker,identity,['taxon_scores.tsv','coverage.tsv'],present=observed,
                      checksum_fields=[('optimization_diagnostics.json','optimization_diagnostics_sha256')]):return
 marker.unlink(missing_ok=True)
 plan=joint.make_plan(pool,mapping,keys,require_all=False)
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
 dump(marker,dict(identity,complete=True,n_taxa=len(scores),convergence_warnings=warnings,iteration_limit=fit.MAX_ITER,optimization_fits=len(fit.FIT_DIAGNOSTICS),float64_retries=sum(len(d['attempts'])>1 for d in fit.FIT_DIAGNOSTICS),max_iterations_used=max(max(d['n_iter']) for d in fit.FIT_DIAGNOSTICS),optimization_diagnostics_sha256=sha(dest/'optimization_diagnostics.json'),seconds=time.time()-t0,hostname=platform.node(),cpu_model=cpu,python=sys.version,numpy=np.__version__,sklearn=sklearn.__version__,script_sha256=sha(__file__),outputs={n:sha(dest/n) for n in ['taxon_scores.tsv','coverage.tsv',*observed]}))
 print(rep,permutation,'seconds',round(time.time()-t0,2),'mean',np.mean([r['improvement'] for r in scores]),flush=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','maps','fit']);ap.add_argument('--workers',type=int,default=4);ap.add_argument('--permutation',type=int,default=0);ap.add_argument('--representation',choices=['evo2','tnf'],default='evo2');a=ap.parse_args()
 if a.mode=='fit':run_unit(a.permutation,a.representation)
 else:
  OUT.mkdir(parents=True,exist_ok=True)
  with directory_lock(OUT,exclusive=True):
   if a.mode=='prepare':prepare()
   else:maps(a.workers)

#!/usr/bin/env python3
"""Inference only for additions using original prediction functions and saved fits."""
import argparse,csv,gzip,hashlib,json,pickle,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[5])));REV=Path(__file__).resolve().parent;ADD=REV/'additions_panel';OLD=ROOT/'pacbio_validation/external_test/train_depth_matched_saturation';ANALYSES=ROOT/'embedding_results/method_benchmark_data_20260503/analyses'
sys.path.insert(0,str(OLD))
CLASSES=('Freshwater','Gut','Marine','Soil','Wastewater');DEPTHS=(5,10,20,50,100,300,500,1000,1500,2000);NEW={'SAMN39834442','SAMN41942391'};GUARD='SAMN20775162'
def rows(p):return list(csv.DictReader(p.open(),delimiter='\t'))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def counts_for(depth,samples,rank,names=False):
 counts={}
 if depth<2000:
  with gzip.open(ADD/'test_time_saturation/taxonomy_counts.jsonl.gz','rt') as f:
   for line in f:
    r=json.loads(line)
    if r['depth']!=depth:continue
    v={}
    for taxid,item in r['counts'][rank].items():
     k=item['name'] if names else taxid;v[k]=v.get(k,0)+int(item['count'])
    counts[(r['replicate'],r['biosample_accession'])]=v
 else:
  for r in samples:
   v={}
   with (ADD/'taxonomy/reports'/f"{r['biosample_accession']}.report.tsv").open() as f:
    for line in f:
     a=line.rstrip('\n').split('\t')
     if len(a)==6 and a[3]==rank and int(a[1])>0:
      k=a[5].strip() if names else a[4];v[k]=v.get(k,0)+int(a[1])
   counts[(1,r['biosample_accession'])]=v
 return counts

def evo2(depth,fold,rep,samples,oldmarker):
 import torch,predict as old
 old.PANEL=ADD;old.FIXED=ADD/'test_time_saturation'
 src=(ANALYSES/'abmil_reconstructed_index_parity_v1/matched_10_train'/f'depth_{depth:04d}'/f'train_rep_{rep:02d}'/f'outer_fold_{fold:02d}' if depth<2000 else Path(oldmarker['identity']['source']))
 ck,hashes=old.checked_checkpoints(src,depth,fold)
 expected=oldmarker.get('source_model_sha256',oldmarker.get('identity',{}).get('source_model_sha256'));assert hashes==expected
 return old.evo2_predictions(ck,depth,samples,old.load_subsets(depth,samples),torch.device('cpu')),{'checkpoints':hashes}

def classical(method,depth,fold,rep,samples,oldmarker,oldfolder):
 root=ANALYSES/'taxonomy_training_matched_fullpluspfp_v1/source_snapshot'
 sys.path[:0]=[str(root/x) for x in ('matched_depth_retrain','taxonomy','environment_attention_optuna','shared','embedding_depth_retrain')]
 from classical import fit_predict
 from common import parse_report
 import classical_ten_predict as old
 old.PANEL=ADD;old.FIXED=ADD/'test_time_saturation'
 modelpath=oldfolder/'fitted_model.pkl';assert sha(modelpath)==oldmarker['model_sha256']
 with modelpath.open('rb') as f:fitted=pickle.load(f)
 counts=old.pacbio_counts(method,depth,samples,parse_report);ids=[r['biosample_accession'] for r in samples]
 result=np.empty((1,1 if depth==2000 else 10,len(samples),5),dtype=np.float32)
 for i in range(result.shape[1]):
  prob,_,converged,_=fit_predict('xgb' if method=='xgb_family' else 'elastic_net',{},[],ids,{}, {s:counts[(i+1,s)] for s in ids},{},0,SimpleNamespace(xgb_jobs=1,enet_max_iter=20000),fitted=fitted)
  assert converged;result[0,i]=prob[:,[old.TRAIN_ORDER.index(c) for c in CLASSES]]
 return result,{'fitted_model_sha256':oldmarker['model_sha256']}

def genus(depth,fold,rep,samples,oldmarker):
 import torch
 ids=[r['biosample_accession'] for r in samples];labels={r['biosample_accession']:CLASSES.index(r['environment']) for r in samples}
 if depth<2000:
  import genus_ten_predict as old
  src=Path(oldmarker['source']);m=json.loads((src/'COMPLETE.json').read_text());splitpath=next(Path(p) for p in m['identity']['inputs'] if p.endswith('core_project_nested_splits.tsv'))
  assert sha(splitpath)==m['identity']['inputs'][str(splitpath)]
  splits=[r for r in rows(splitpath) if int(r['outer_fold'])==fold];train=sorted({r['biosample_accession'] for r in splits if r['split_role']=='inner_train'})
  train_labels={r['biosample_accession']:CLASSES.index(r['environment']) for r in splits}
  train_counts,_=old.load_rank(old.BASE/'reports_low9',depth,set(train),range(rep,rep+1),'genus')
  prior=None if any(not train_counts[(rep,s)] for s in train) else old.class_prior(train,train_labels)
  counts=counts_for(depth,samples,'G');result=np.empty((3,10,len(samples),5),np.float32);hashes=[]
  for seed in (1,2,3):
   p=src/f'model_seed_{seed}.pt';assert sha(p)==m['artifacts'][p.name];hashes.append(sha(p));ck=torch.load(p,map_location='cpu',weights_only=False);c=ck['candidate'];v=ck['vocabulary'];n=ck['state_dict']['taxon_embedding.weight'].shape[0]
   model=old.TaxonAttentionMIL(n,int(c['embedding_dim']),int(c['attention_hidden_dim']),5,float(c['dropout']),str(c['attention_type']),str(c['classifier_head_type']),int(c['classifier_hidden_dim']));model.load_state_dict(ck['state_dict']);model.eval()
   for i in range(10):result[seed-1,i],_=old.predict(model,old.bags(ids,i+1,counts,v,labels,empty_prior=prior),torch.device('cpu'))
 else:
  import genus_2000_predict as old
  src=Path(oldmarker['source']);pb=[old.sample(r['biosample_accession'],r['environment'],ADD/'taxonomy/reports'/f"{r['biosample_accession']}.report.tsv") for r in samples];result=np.empty((3,1,len(samples),5),np.float32);hashes=[]
  for seed in (1,2,3):
   p=src/'final_refit'/f'seed_{seed}'/'model.pt';hashes.append(sha(p));ck=torch.load(p,map_location='cpu',weights_only=False);c=ck['candidate'];v=ck['vocabulary']
   model=old.TaxonAttentionMIL(len(v),int(c['embedding_dim']),int(c['attention_hidden_dim']),5,float(c['dropout']),str(c['attention_type']),str(c['classifier_head_type']),int(c['classifier_hidden_dim']));model.load_state_dict(ck['state_dict']);model.eval()
   result[seed-1,0],_=old.predict(model,old.make_bags(pb,v),torch.device('cpu'))
 assert hashes==oldmarker['source_model_sha256']
 return result,{'checkpoints':hashes}

def anchor(depth,fold,rep,samples,oldmarker,oldfolder):
 import gmm_ten_predict as old
 modelpath=oldfolder/'fitted_model.pkl';assert sha(modelpath)==oldmarker['model_sha256']
 with modelpath.open('rb') as f:pca,candidate,models=pickle.load(f)
 assert tuple(old.original.ENVIRONMENTS)==CLASSES
 matrix=np.load(ADD/'packed_panel/embeddings.npy',mmap_mode='r');projected=[pca.transform(np.asarray(matrix[i])).astype(np.float32)[:,:candidate.pca_dim] for i in range(len(samples))]
 if depth==2000:inds=np.broadcast_to(np.arange(2000),(1,len(samples),2000))
 else:
  with np.load(ADD/'test_time_saturation/subset_indices.npz') as f:
   assert f['sample_ids'].astype(str).tolist()==[r['biosample_accession'] for r in samples]
   inds=f['indices'][[i for i,d in enumerate(f['depths']) if int(d)==depth],:,:depth].astype(np.int32)
 result=np.empty((3,len(inds),len(samples),5),np.float32)
 for k,(model,transform,classifier) in enumerate(models):
  for i in range(len(inds)):
   x=np.vstack([old.original.stable_read_membership(projected[j][inds[i,j]],model) for j in range(len(samples))]);result[k,i]=old.original.downstream_probabilities(transform,classifier,x)
 return result,{'fitted_model_sha256':oldmarker['model_sha256']}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--method',required=True,choices=['evo2_abmil','taxonomy_abmil_genus','xgb_family','enet_species','gmm_anchor']);ap.add_argument('--fold',required=True,type=int);ap.add_argument('--train-rep',required=True,type=int);ap.add_argument('--depth',type=int);a=ap.parse_args()
 samples=rows(ADD/'packed_panel/samples.tsv');ids=[r['biosample_accession'] for r in samples];assert set(ids)==NEW|{GUARD};gi=ids.index(GUARD);ni=[i for i,s in enumerate(ids) if s in NEW]
 oldids=[r['biosample_accession'] for r in rows(OLD.parent/'packed_panel/samples.tsv')];oldgi=oldids.index(GUARD)
 depths=[a.depth] if a.depth else DEPTHS[:-1]+((2000,) if a.train_rep==1 else ())
 for depth in depths:
  path=Path(a.method)/f'depth_{depth:04d}'/f'train_rep_{a.train_rep:02d}'/f'outer_fold_{a.fold:02d}';folder=OLD/'ten_train_repeats'/path;target=REV/'additions_predictions'/path;target.mkdir(parents=True,exist_ok=True)
  if (target/'COMPLETE.json').exists():
   m=json.loads((target/'COMPLETE.json').read_text());assert sha(target/'probabilities.npz')==m['probabilities_sha256'];print('[SKIP]',path,flush=True);continue
  marker=json.loads((folder/'COMPLETE.json').read_text());assert sha(folder/'probabilities.npz')==marker['probabilities_sha256']
  if a.method=='evo2_abmil':result,identity=evo2(depth,a.fold,a.train_rep,samples,marker)
  elif a.method=='taxonomy_abmil_genus':result,identity=genus(depth,a.fold,a.train_rep,samples,marker)
  elif a.method=='gmm_anchor':result,identity=anchor(depth,a.fold,a.train_rep,samples,marker,folder)
  else:result,identity=classical(a.method,depth,a.fold,a.train_rep,samples,marker,folder)
  with np.load(folder/'probabilities.npz') as f:expected=f['probabilities'][:,:,oldgi,:]
  error=float(np.abs(result[:,:,gi,:]-expected).max());assert error<=5e-5,(path,error)
  assert np.isfinite(result).all() and np.allclose(result.sum(-1),1,atol=1e-5)
  output=target/'probabilities.npz';np.savez_compressed(output,probabilities=result[:,:,ni,:],sample_ids=np.asarray([ids[i] for i in ni]))
  (target/'COMPLETE.json').write_text(json.dumps(dict(method=a.method,depth=depth,fold=a.fold,training_replicate=a.train_rep,model_identity=identity,model_refit=False,old_completion_sha256=sha(folder/'COMPLETE.json'),compatibility_sample=GUARD,compatibility_max_abs_error=error,probabilities_sha256=sha(output),script_sha256=sha(Path(__file__)),python=sys.executable),indent=2)+'\n')
  print('[COMPLETE]',path,'compatibility',error,flush=True)
if __name__=='__main__':main()

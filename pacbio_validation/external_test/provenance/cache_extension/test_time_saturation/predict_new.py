#!/usr/bin/env python3
"""Use original frozen full-core models; new samples plus a cached parity sample."""
import argparse,csv,gzip,hashlib,importlib.util,json,pickle,sys
from pathlib import Path
import numpy as np
ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[6])));OLD=ROOT/'pacbio_validation/external_test';REV=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent;ADD=REV/'additions_panel';SRC=OLD/'test_time_saturation'
CLASSES=('Freshwater','Gut','Marine','Soil','Wastewater');GUARD='SAMN20775162';NEW={'SAMN39834442','SAMN41942391'}
def rows(p):return list(csv.DictReader(p.open(),delimiter='\t'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(name,p):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--method',required=True);ap.add_argument('--task-id',type=int,required=True);a=ap.parse_args();fold,seed=divmod(a.task_id-1,10 if a.method=='evo2_abmil_10seed' else 3);member=f'member_fold{fold+1:02d}_seed{seed+1:02d}'
 samples=rows(ADD/'packed_panel/samples.tsv');ids=[r['biosample_accession'] for r in samples];assert set(ids)==NEW|{GUARD};gi=ids.index(GUARD)
 with np.load(ADD/'test_time_saturation/subset_indices.npz') as f:assert f['sample_ids'].astype(str).tolist()==ids;depths=f['depths'].astype(int).tolist()+[2000];reps=f['replicates'].astype(int).tolist()+[1];indices=[x[:,:d].astype(int) for x,d in zip(f['indices'],f['depths'])]+[np.broadcast_to(np.arange(2000),(3,2000))]
 target=OUT/'additions'/a.method/member;target.mkdir(parents=True,exist_ok=True)
 if (target/'COMPLETE.json').exists():assert sha(target/'predictions.tsv')==json.loads((target/'COMPLETE.json').read_text())['predictions_sha256'];return
 if a.method=='evo2_abmil_10seed' and seed<3:
  src=OUT/'additions/evo2_abmil_3seed'/member;m=json.loads((src/'COMPLETE.json').read_text());assert sha(src/'predictions.tsv')==m['predictions_sha256'];result=rows(src/'predictions.tsv')
  for r in result:r['method']=a.method
  p=target/'predictions.tsv'
  with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(result[0]),delimiter='\t');w.writeheader();w.writerows(result)
  m.update(method=a.method,predictions_sha256=sha(p),reused_addition_member=str(src));(target/'COMPLETE.json').write_text(json.dumps(m,indent=2)+'\n');print('[REUSE]',member,flush=True);return

 if a.method.startswith('evo2_abmil_'):
  import torch
  m=load('original_fixed_evo',SRC/'evo2_members.py');task=next(r for r in m.read_tsv(m.OLD/'inputs/evo2_abmil_10seed_members.tsv') if r['member_id']==member.removeprefix('member_'))
  archive=m.OLD/'evo2_abmil_10seed/members'/member;modelpath=archive/'model.pt'
  if modelpath.exists():expected=json.loads((archive/'COMPLETE.json').read_text())['model_sha256']
  else:adopt=json.loads((archive/'ADOPTED.json').read_text());modelpath=Path(adopt['source_model']);expected=adopt['source_model_sha256']
  assert sha(modelpath)==expected;ck=torch.load(modelpath,map_location='cpu',weights_only=False);candidate=json.loads(task['candidate_json']);assert candidate==ck['candidate']
  matrix=np.load(OUT/'pca'/f"abmil_{candidate['pca_dim']}"/'panel.npy',mmap_mode='r');model=m.embedding_model(candidate,int(candidate['pca_dim']));model.load_state_dict(ck['state_dict']);model.eval();labels=np.array([m.ENV_TO_INDEX[r['environment']] for r in samples]);device=torch.device('cpu')
  def predict(i):
   bags=[torch.from_numpy(np.asarray(matrix[j,indices[i][j]])) for j in range(3)]
   with torch.inference_mode():p=np.asarray(m.evaluate_bags(model,bags,None,labels,8,device)['probs'])
   return p[:,[m.ENVIRONMENTS.index(c) for c in CLASSES]]
 elif a.method=='gmm_anchor':
  m=load('original_fixed_gmm',SRC/'gmm_members.py');source=m.OLD/'gmm_anchor/members'/member;modelpath=source/'model.pkl';expected=json.loads((source/'COMPLETE.json').read_text())['model_sha256'];assert sha(modelpath)==expected
  with modelpath.open('rb') as f:fitted=pickle.load(f)
  matrix=np.load(OUT/'pca'/f'gmm_fold_{fold+1:02d}'/'panel.npy',mmap_mode='r');responsibilities=[fitted['gmm'].predict_proba(np.asarray(x)) for x in matrix]
  def predict(i):
   membership=np.vstack([x[indices[i][j]].mean(axis=0) for j,x in enumerate(responsibilities)]);p=m.downstream_probabilities(fitted['transform'],fitted['classifier'],membership)
   return p[:,[m.ENVIRONMENTS.index(c) for c in CLASSES]]
 else:
  m=load('original_fixed_taxonomy',SRC/'taxonomy_members.py');m.OUT=ADD/'test_time_saturation';counts=m.load_counts(samples);source=m.OLD/a.method/'members'/member
  # Full-depth counts use the original Kraken report clade counts and names.
  for r in samples:
   byrank={rank:{} for rank in ('F','G','S')}
   with (ADD/'taxonomy/reports'/f"{r['biosample_accession']}.report.tsv").open() as f:
    for line in f:
     v=line.rstrip('\n').split('\t')
     if len(v)==6 and v[3] in byrank and int(v[1])>0:byrank[v[3]][v[4]]={'name':v[5].strip(),'count':int(v[1])}
   counts[(2000,1,r['biosample_accession'])]={'counts':byrank}
  if a.method.startswith('taxonomy_abmil_'):
   import torch
   from run_nested_cv import TaxonAttentionMIL
   modelpath=source/'model.pt';ck=torch.load(modelpath,map_location='cpu',weights_only=False);c=ck['candidate'];vocabulary=ck['vocabulary'];model=TaxonAttentionMIL(len(vocabulary),int(c['embedding_dim']),int(c['attention_hidden_dim']),5,float(c['dropout']),str(c['attention_type']),str(c['classifier_head_type']),int(c['classifier_hidden_dim']));model.load_state_dict(ck['state_dict']);model.eval()
  else:
   modelpath=source/'model/model.pkl'
   with modelpath.open('rb') as f:model=pickle.load(f)
  expected=json.loads((source/'COMPLETE.json').read_text())['model_sha256'];assert sha(modelpath)==expected
  def predict(i):
   subset={s:counts[(depths[i],reps[i],s)] for s in ids};p=m.abmil(model,vocabulary,subset,samples,'G' if a.method.endswith('genus') else 'S') if a.method.startswith('taxonomy_abmil_') else m.classical(model,a.method,subset,samples)
   return p[:,[m.ENVIRONMENTS.index(c) for c in CLASSES]]
 oldfolder='evo2_abmil_10seed' if a.method=='evo2_abmil_3seed' else a.method
 refs={(int(r['depth']),int(r['replicate'])):r for r in rows(SRC/oldfolder/'members'/member/'predictions.tsv') if r['biosample_accession']==GUARD};full=next(r for r in rows(OLD/oldfolder/'members'/member/'predictions.tsv') if r['biosample_accession']==GUARD);refs[(2000,1)]=full
 result=[];errors=[]
 for i,(depth,rep) in enumerate(zip(depths,reps)):
  prob=predict(i);reference=np.array([float(refs[(depth,rep)][f'prob_{c}']) for c in CLASSES]);error=float(np.abs(prob[gi]-reference).max());errors.append(error)
  assert error<=5e-5,(a.method,member,depth,rep,error)
  assert np.isfinite(prob).all() and np.allclose(prob.sum(-1),1,atol=1e-5)
  for j,s in enumerate(ids):
   if s in NEW:result.append(dict(method=a.method,member=member,depth=depth,replicate=rep,biosample_accession=s,true_label=samples[j]['environment'],predicted_label=CLASSES[int(prob[j].argmax())],**{f'prob_{c}':float(p) for c,p in zip(CLASSES,prob[j])}))
 p=target/'predictions.tsv'
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(result[0]),delimiter='\t');w.writeheader();w.writerows(result)
 (target/'COMPLETE.json').write_text(json.dumps(dict(method=a.method,member=member,source_model=str(modelpath),source_model_sha256=expected,model_refit=False,compatibility_sample=GUARD,compatibility_max_abs_error=max(errors),predictions_sha256=sha(p),n_rows=len(result),script_sha256=sha(Path(__file__))),indent=2)+'\n');print('[COMPLETE]',a.method,member,max(errors),flush=True)
if __name__=='__main__':main()

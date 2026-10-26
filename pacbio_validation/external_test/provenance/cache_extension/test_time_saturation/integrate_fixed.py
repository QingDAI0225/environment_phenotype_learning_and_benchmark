#!/usr/bin/env python3
"""Reuse old fixed-model predictions exactly; append additions and rescore new groups."""
import csv,hashlib,importlib.util,json,sys
from pathlib import Path
import numpy as np
ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[6])));REV=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent;OLD=ROOT/'pacbio_validation/external_test/test_time_saturation'
sys.path.insert(0,str(OLD))
import aggregate as original
import plot_panels as plotting
METHODS=tuple(x for x in plotting.METHODS if x not in {'kmeans_xgb','kmeans_lda'});CLASSES=original.CLASSES
CONDITIONS=[(d,r) for d in plotting.DEPTHS for r in range(1,11)]+[(2000,1)]
def rows(p):return list(csv.DictReader(p.open(),delimiter='\t'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 groups={r['biosample']:r for r in rows(REV/'evaluation_groups.tsv')};meta=rows(REV/'packed_panel/samples.tsv');ids=[r['biosample_accession'] for r in meta];truth=[r['environment'] for r in meta];index={s:i for i,s in enumerate(ids)};newids=ids[148:];assert set(newids)=={'SAMN39834442','SAMN41942391'}
 old_hash=sha(OLD/'predictions.tsv');cached={}
 with (OLD/'predictions.tsv').open() as f:
  for r in csv.DictReader(f,delimiter='\t'):
   if r['method'] not in METHODS:continue
   assert int(r['model_replication'])==1;key=(r['method'],int(r['depth']),int(r['replicate']),r['biosample_accession']);assert key not in cached;cached[key]=r
 assert len(cached)==len(METHODS)*91*148
 predictions=[];metrics=[];summary=[];audit=[]
 for method in METHODS:
  nseeds=10 if method=='evo2_abmil_10seed' else 3
  sums=np.zeros((91,2,5),dtype=np.float64);ci={c:i for i,c in enumerate(CONDITIONS)}
  for fold in range(1,7):
   for seed in range(1,nseeds+1):
    folder=OUT/'additions'/method/f'member_fold{fold:02d}_seed{seed:02d}';m=json.loads((folder/'COMPLETE.json').read_text());assert sha(folder/'predictions.tsv')==m['predictions_sha256'];assert m['compatibility_max_abs_error']<=5e-5 and not m['model_refit'];seen=set()
    for r in rows(folder/'predictions.tsv'):
     c=(int(r['depth']),int(r['replicate']));s=r['biosample_accession'];key=(c,s);assert key not in seen;seen.add(key);sums[ci[c],newids.index(s)]+=[float(r[f'prob_{cl}']) for cl in CLASSES]
    assert len(seen)==182;audit.append(dict(method=method,fold=fold,seed=seed,source_model=m['source_model'],source_model_sha256=m['source_model_sha256'],compatibility_max_abs_error=m['compatibility_max_abs_error'],reused_addition_member=m.get('reused_addition_member','')))
  added=sums/(6*nseeds)
  for k,(depth,rep) in enumerate(CONDITIONS):
   prob=np.empty((150,5),np.float64)
   for i,s in enumerate(ids):
    if s not in newids:
     r=dict(cached[(method,depth,rep,s)]);r['panel']=groups[s]['evaluation_panel'];prob[i]=[float(r[f'prob_{cl}']) for cl in CLASSES]
    else:
     v=added[k,newids.index(s)];prob[i]=v;r=dict(method=method,depth=depth,replicate=rep,model_replication=1,biosample_accession=s,panel=groups[s]['evaluation_panel'],source_panel='challenging',true_label=truth[i],predicted_label=CLASSES[int(v.argmax())],**{f'prob_{cl}':float(x) for cl,x in zip(CLASSES,v)})
    predictions.append(r)
   assert np.isfinite(prob).all() and np.allclose(prob.sum(-1),1,atol=1e-5)
   for panel in ('all','canonical','challenging'):
    selected=[panel if groups[s]['evaluation_panel'] in ('canonical','challenging') and (panel=='all' or groups[s]['evaluation_panel']==panel) else 'none' for s in ids]
    metrics.append(dict(method=method,panel=panel,depth=depth,replicate=rep,model_replication=1,**original.score(truth,prob,selected)))
  for panel in ('all','canonical','challenging'):
   for depth in (*plotting.DEPTHS,2000):
    rr=[r for r in metrics if r['method']==method and r['panel']==panel and r['depth']==depth];record=dict(method=method,panel=panel,depth=depth,n_replicates=len(rr),n_model_replications=1,n_fixed_model_members=6*nseeds,n_samples=rr[0]['n_samples'])
    for metric in ('accuracy','balanced_accuracy','macro_f1_all5','macro_f1_observed'):
     v=np.array([r[metric] for r in rr]);record[metric+'_mean']=float(v.mean());record[metric+'_se']=float(v.std(ddof=1)/np.sqrt(len(v))) if len(v)>1 else 0.
    summary.append(record)
  print('[AGGREGATED]',method,flush=True)
 for name,r in [('predictions',predictions),('metrics',metrics),('summary',summary),('model_reuse_audit',audit)]:original.write(OUT/f'{name}.tsv',r)
 plotting.plot_panels(summary,OUT)
 # Compare the final exported columns directly with the old cached table.
 probcols=[f'prob_{cl}' for cl in CLASSES]+['predicted_label'];verified=0
 for r in rows(OUT/'predictions.tsv'):
  s=r['biosample_accession']
  if s in newids:continue
  key=(r['method'],int(r['depth']),int(r['replicate']),s);assert all(r[c]==cached[key][c] for c in probcols);verified+=1
 assert verified==len(cached)
 for panel,n in [('canonical',48),('challenging',85),('all',133)]:assert {r['n_samples'] for r in summary if r['panel']==panel}=={n}
 payload=dict(status='complete',analysis='fixed full-core ONT models; test-time read-depth saturation',methods=METHODS,canonical_samples=48,challenging_samples=85,n_new_samples=2,new_model_fits=0,new_embeddings=0,old_samples_reused=148,old_prediction_rows_reused_exactly=verified,source_old_predictions_sha256=old_hash,predictions_sha256=sha(OUT/'predictions.tsv'),summary_sha256=sha(OUT/'summary.tsv'),evaluation_groups_sha256=sha(REV/'evaluation_groups.tsv'),png_sha256=sha(OUT/'pacbio_test_time_saturation_AB.png'),max_compatibility_error=max(r['compatibility_max_abs_error'] for r in audit),display='point-and-line A/B; no CI or SE shown',test_subsets_per_low_depth=10,full_depth_subsets=1)
 (OUT/'FIXED_SATURATION_COMPLETE.json').write_text(json.dumps(payload,indent=2)+'\n')
 print('[COMPLETE] revised fixed-model test-time saturation; old probabilities unchanged',flush=True)
if __name__=='__main__':main()

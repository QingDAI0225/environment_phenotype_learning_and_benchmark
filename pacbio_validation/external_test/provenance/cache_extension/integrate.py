#!/usr/bin/env python3
"""Combine cached 148-sample arrays with two additions, then reuse original scoring."""
import csv,hashlib,importlib.util,inspect,json,sys
from pathlib import Path
import numpy as np
ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[5])));REV=Path(__file__).resolve().parent;OLD=ROOT/'pacbio_validation/external_test/train_depth_matched_saturation';OUT=REV/'train_depth_matched_saturation';DEPTHS=(5,10,20,50,100,300,500,1000,1500,2000);METHODS=('xgb_family','enet_species','taxonomy_abmil_genus','evo2_abmil','gmm_anchor')
def rows(p):return list(csv.DictReader(p.open(),delimiter='\t'))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 plan=json.loads((REV/'PLAN.json').read_text());assert sha(OLD/'predictions.tsv')==plan['old_predictions_sha256'];assert sha(REV/'evaluation_groups.tsv')==plan['new_groups_sha256']
 ids=[r['biosample_accession'] for r in rows(REV/'packed_panel/samples.tsv')];assert len(ids)==150
 audit=[]
 for method in METHODS:
  for depth in DEPTHS:
   for rep in range(1,2 if depth==2000 else 11):
    for fold in range(1,7):
     part=Path(method)/f'depth_{depth:04d}'/f'train_rep_{rep:02d}'/f'outer_fold_{fold:02d}';src=OLD/'ten_train_repeats'/part;new=REV/'additions_predictions'/part;dst=OUT/'ten_train_repeats'/part;dst.mkdir(parents=True,exist_ok=True)
     oldmarker=json.loads((src/'COMPLETE.json').read_text());newmarker=json.loads((new/'COMPLETE.json').read_text());assert sha(src/'probabilities.npz')==oldmarker['probabilities_sha256'];assert sha(new/'probabilities.npz')==newmarker['probabilities_sha256'];assert newmarker['old_completion_sha256']==sha(src/'COMPLETE.json')
     assert newmarker['compatibility_max_abs_error']<=5e-5 and not newmarker['model_refit']
     with np.load(src/'probabilities.npz') as a,np.load(new/'probabilities.npz') as b:
      assert a['sample_ids'].astype(str).tolist()==ids[:148]
      ni=b['sample_ids'].astype(str).tolist();assert set(ni)==set(ids[148:]);newprob=b['probabilities'][:,:,[ni.index(s) for s in ids[148:]],:];combined=np.concatenate([a['probabilities'],newprob],axis=2)
      assert np.array_equal(combined[:,:,:148,:],a['probabilities'])
     output=dst/'probabilities.npz';np.savez_compressed(output,probabilities=combined,sample_ids=np.array(ids))
     marker=dict(oldmarker);marker.update(probabilities_sha256=sha(output),old_cached_predictions_sha256=oldmarker['probabilities_sha256'],addition_predictions_sha256=newmarker['probabilities_sha256'],addition_compatibility_max_abs_error=newmarker['compatibility_max_abs_error'],n_reused_samples=148,n_additional_samples=2,shape=list(combined.shape),revision_evaluation_groups_sha256=plan['new_groups_sha256'])
     (dst/'COMPLETE.json').write_text(json.dumps(marker,indent=2)+'\n');audit.append(dict(method=method,depth=depth,training_replicate=rep,fold=fold,old_samples_reused_exactly=148,new_samples=2,compatibility_max_abs_error=newmarker['compatibility_max_abs_error']))
  print('[MERGED]',method,flush=True)
 with (OUT/'reuse_audit.tsv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(audit[0]),delimiter='\t');w.writeheader();w.writerows(audit)
 # Same fold/seed/train/test estimator, confidence intervals and plots as before.
 sys.path.insert(0,str(OLD));import aggregate
 aggregate.OUT=OUT;aggregate.PANEL=REV
 import aggregate_ten
 adapted=inspect.getsource(aggregate_ten.main).replace('148','150')
 (OUT/'aggregate_main_adapter.py').write_text(adapted)
 exec(compile(adapted,str(OUT/'aggregate_main_adapter.py'),'exec'),aggregate_ten.__dict__)
 aggregate_ten.main()
 import paired_method_comparisons
 paired_method_comparisons.main()
 # Independently verify every reused per-sample probability in the final TSV.
 fields=['method','depth','training_replicate','test_replicate','biosample_accession'];probcols=[f'prob_{c}' for c in aggregate.CLASSES]
 original={tuple(r[k] for k in fields):tuple(r[k] for k in probcols+['predicted_label']) for r in rows(OLD/'predictions.tsv')}
 verified=0;newrows=0
 for r in rows(OUT/'predictions.tsv'):
  key=tuple(r[k] for k in fields)
  if key in original:
   assert tuple(r[k] for k in probcols+['predicted_label'])==original[key];verified+=1
  else:assert r['biosample_accession'] in ids[148:];newrows+=1
 assert verified==len(original)
 summary=rows(OUT/'summary.tsv');assert len(summary)==150
 for panel,n in [('canonical',48),('challenging',85),('all',133)]:assert {int(r['n_samples']) for r in summary if r['panel']==panel}=={n}
 (OUT/'REVISION_COMPLETE.json').write_text(json.dumps(dict(status='complete',n_reused_prediction_samples=148,n_additional_prediction_samples=2,n_evaluation_samples=133,canonical_samples=48,challenging_samples=85,old_prediction_rows_reused_exactly=verified,new_prediction_rows=newrows,max_compatibility_error=max(r['compatibility_max_abs_error'] for r in audit),new_model_fits=0,new_evo2_embedding_samples=2,old_prediction_table_sha256=plan['old_predictions_sha256'],new_prediction_table_sha256=sha(OUT/'predictions.tsv'),evaluation_groups_sha256=sha(REV/'evaluation_groups.tsv'),summary_sha256=sha(OUT/'summary.tsv'),png_sha256=sha(OUT/'pacbio_train_depth_matched_saturation_AB.png'),script_sha256=sha(Path(__file__))),indent=2)+'\n')
 # Publish a pointer only after the complete reuse and scoring audit passes.
 current=dict(revision='revision_20261014',results=str(OUT),evaluation_groups=str(REV/'evaluation_groups.tsv'),completion_sha256=sha(OUT/'REVISION_COMPLETE.json'),status='complete')
 for folder in [OLD.parent,OLD]:
  temporary=folder/'CURRENT_RESULTS.json.tmp';temporary.write_text(json.dumps(current,indent=2)+'\n');temporary.replace(folder/'CURRENT_RESULTS.json')
 groups=rows(REV/'evaluation_groups.tsv');panel_counts=[]
 for environment in ['gut','marine','soil','wastewater','freshwater']:
  record={'environment':environment}
  for panel in ['canonical','challenging']:
   selected=[r for r in groups if r['environment']==environment and r['evaluation_panel']==panel]
   record[panel+'_biosamples']=len(selected);record[panel+'_bioprojects']=len({r['bioproject'] for r in selected})
  panel_counts.append(record)
 with (OUT/'panel_counts.tsv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(panel_counts[0]),delimiter='\t');w.writeheader();w.writerows(panel_counts)
 print('[COMPLETE] revised panels; every original prediction row reused exactly',flush=True)
if __name__=='__main__':main()

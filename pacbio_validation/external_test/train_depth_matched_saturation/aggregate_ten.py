#!/usr/bin/env python3
"""Score each training repeat separately, then average repeat-level PacBio scores."""
from matched_panel import evaluation_panels, ordered_samples
import argparse,json,sys
from pathlib import Path
import numpy as np
from scoring import OUT,CLASSES,DEPTHS,METHODS,SEEDS,digest,score,write_tsv
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from method_reports import check_probabilities, report_directory, stage_report
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS);args=ap.parse_args()
 methods=[m for m in METHODS if m in args.methods]
 directory=report_directory(OUT,methods,METHODS)
 samples=ordered_samples();ids=[r['biosample_accession'] for r in samples];truth=[r['environment'] for r in samples]
 groups=evaluation_panels(samples)
 selections={panel:np.array([i for i,s in enumerate(ids) if groups[s] in (('typical','challenging') if panel=='all' else (panel,))]) for panel in ('all','typical','challenging')}
 metrics=[];training=[];summaries=[];predictions=[];parity=[]
 for method in methods:
  for depth in DEPTHS:
   ntrain=1 if depth==2000 else 10;ntest=1 if depth==2000 else 10
   for trainrep in range(1,ntrain+1):
    arrays=[]
    for fold in range(1,7):
     folder=OUT/'ten_train_repeats'/method/f'depth_{depth:04d}'/f'train_rep_{trainrep:02d}'/f'outer_fold_{fold:02d}'
     marker=json.loads((folder/'COMPLETE.json').read_text());p=folder/'probabilities.npz'
     if digest(p)!=marker['probabilities_sha256']:raise RuntimeError(f'Predictions changed: {p}')
     with np.load(p) as f:
      sample_ids=f['sample_ids'].astype(str).tolist()
      positions={sample:index for index,sample in enumerate(sample_ids)}
      if len(sample_ids)!=len(ids) or positions.keys()!=set(ids):
       raise ValueError(f'BioSample identifiers differ: {p}')
      a=f['probabilities']
     if a.shape!=(SEEDS[method],ntest,len(ids),5):raise RuntimeError(f'Bad shape: {p} {a.shape}')
     check_probabilities(a,p)
     arrays.append(a[:,:, [positions[sample] for sample in ids], :])
     errors=marker.get('ont_parity_max_abs_error_by_seed')
     if errors is None and 'parity_max_abs_error' in marker: errors=[marker['parity_max_abs_error']]
     if errors: parity.append({'method':method,'depth':depth,'training_replicate':trainrep,'fold':fold,'max_abs_error':max(errors)})
    # Ensemble only the six folds and within-training-repeat model seeds.
    mean=np.stack(arrays).mean(axis=(0,1))
    for rep,prob in enumerate(mean,1):
     for i,s in enumerate(ids):
      predictions.append({'method':method,'depth':depth,'training_replicate':trainrep,'test_replicate':rep,'biosample_accession':s,'evaluation_panel':groups[s],'true_label':truth[i],'predicted_label':CLASSES[int(prob[i].argmax())],**{f'prob_{cl}':float(v) for cl,v in zip(CLASSES,prob[i])}})
     for panel,selected in selections.items():metrics.append({'method':method,'panel':panel,'depth':depth,'training_replicate':trainrep,'test_replicate':rep,**score(truth,prob,selected)})
    for panel in selections:
     subset=[r for r in metrics if r['method']==method and r['depth']==depth and r['training_replicate']==trainrep and r['panel']==panel]
     training.append({'method':method,'panel':panel,'depth':depth,'training_replicate':trainrep,'n_test_replicates':ntest,'n_samples':len(selections[panel]),**{k:float(np.mean([r[k] for r in subset])) for k in ('accuracy','balanced_accuracy','macro_f1_all5','macro_f1_observed')}})
   for panel in selections:
    subset=[r for r in training if r['method']==method and r['depth']==depth and r['panel']==panel]
    row={'method':method,'panel':panel,'depth':depth,'n_train_replicates':ntrain,'n_test_replicates':ntest,'n_evaluations':ntrain*ntest,'n_models_per_train_replicate':6*SEEDS[method],'n_samples':len(selections[panel])}
    for k in ('accuracy','balanced_accuracy','macro_f1_all5','macro_f1_observed'):
     v=np.array([r[k] for r in subset]);row[k+'_mean']=float(v.mean());row[k+'_se']=float(v.std(ddof=1)/np.sqrt(ntrain)) if ntrain>1 else 0.0
    summaries.append(row)
 import confidence_intervals
 with stage_report(directory,'TEN_REPEATS_COMPLETE.json',optional_files=('ont_prediction_checks.tsv',)) as out:
  for name,data in [('predictions',predictions),('metrics',metrics),('training_repeat_metrics',training),('summary',summaries)]:
   write_tsv(out/f'{name}.tsv',data)
  if parity:
   write_tsv(out/'ont_prediction_checks.tsv',parity)
  confidence_intervals.compute(out)
  (out/'TEN_REPEATS_COMPLETE.json').write_text(json.dumps({'methods':methods,'low_depth_training_repeats':10,'low_depth_test_repeats':10,'aggregation':'average fold/seed probabilities within each training repeat; score each training/test pair separately; average F1 over test repeats then training repeats','endpoint_training_repeats':1,'summary_sha256':digest(out/'summary.tsv'),'confidence_intervals_sha256':digest(out/'confidence_intervals.tsv'),'ci_manifest_sha256':digest(out/'CI_COMPLETE.json'),'uncertainty':'95% stratified BioProject cluster bootstrap CI'},indent=2)+'\n')
 print('[COMPLETE]',directory/'summary.tsv',flush=True)
if __name__=='__main__':main()

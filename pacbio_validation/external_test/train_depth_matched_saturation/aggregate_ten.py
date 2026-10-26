#!/usr/bin/env python3
"""Score each training repeat separately, then average repeat-level PacBio scores."""
import argparse,json,shutil
import numpy as np
from aggregate import OUT,PANEL,CLASSES,DEPTHS,SEEDS,read_tsv,digest,score,write_tsv
ALL=('xgb_family','enet_species','taxonomy_abmil_genus','evo2_abmil','gmm_anchor')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--methods',nargs='+',choices=ALL,default=list(ALL));args=ap.parse_args()
 samples=read_tsv(PANEL/'packed_panel/samples.tsv');ids=[r['biosample_accession'] for r in samples];truth=[r['environment'] for r in samples]
 groups={r['biosample']:r['evaluation_panel'] for r in read_tsv(PANEL/'evaluation_groups.tsv')}
 selections={panel:np.array([i for i,s in enumerate(ids) if groups[s] in (('canonical','challenging') if panel=='all' else (panel,))]) for panel in ('all','canonical','challenging')}
 metrics=[];training=[];summaries=[];predictions=[];parity=[]
 for method in args.methods:
  for depth in DEPTHS:
   ntrain=1 if depth==2000 else 10;ntest=1 if depth==2000 else 10
   for trainrep in range(1,ntrain+1):
    arrays=[]
    for fold in range(1,7):
     folder=OUT/'ten_train_repeats'/method/f'depth_{depth:04d}'/f'train_rep_{trainrep:02d}'/f'outer_fold_{fold:02d}'
     marker=json.loads((folder/'COMPLETE.json').read_text());p=folder/'probabilities.npz'
     if digest(p)!=marker['probabilities_sha256']:raise RuntimeError(f'Predictions changed: {p}')
     with np.load(p) as f:
      if f['sample_ids'].astype(str).tolist()!=ids:raise RuntimeError(f'Sample order mismatch: {p}')
      a=f['probabilities']
     if a.shape!=(SEEDS[method],ntest,148,5):raise RuntimeError(f'Bad shape: {p} {a.shape}')
     arrays.append(a)
     errors=marker.get('ont_parity_max_abs_error_by_seed',[marker.get('parity_max_abs_error',0)])
     parity.append({'method':method,'depth':depth,'training_replicate':trainrep,'fold':fold,'max_abs_error':max(errors),'source':marker.get('source',marker.get('identity',{}).get('source',''))})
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
 for name,data in [('predictions',predictions),('metrics',metrics),('training_repeat_metrics',training),('summary',summaries),('ten_repeat_parity',parity)]:write_tsv(OUT/f'{name}.tsv',data)
 import confidence_intervals
 confidence_intervals.compute()
 import plot
 plot.STYLES=tuple(s for s in plot.STYLES if s[0] in args.methods);plot.main()
 for ext in ('png','pdf'):shutil.copy2(OUT/f'pacbio_train_depth_matched_saturation_AB.{ext}',OUT/f'pacbio_train_depth_matched_saturation_4methods_preview_AB.{ext}')
 for name in ('summary','metrics','predictions'):
  f=OUT/f'{name}_4methods_preview.tsv'
  if f.exists():f.unlink()
 (OUT/'TEN_REPEATS_COMPLETE.json').write_text(json.dumps({'methods':args.methods,'low_depth_training_repeats':10,'low_depth_test_repeats':10,'aggregation':'average fold/seed probabilities within each training repeat; score each training/test pair separately; average F1 over test repeats then training repeats','endpoint_training_repeats':1,'summary_sha256':digest(OUT/'summary.tsv'),'png_sha256':digest(OUT/'pacbio_train_depth_matched_saturation_AB.png'),'confidence_intervals_sha256':digest(OUT/'confidence_intervals.tsv'),'ci_manifest_sha256':digest(OUT/'CI_COMPLETE.json'),'uncertainty':'95% stratified BioProject cluster bootstrap CI'},indent=2)+'\n')
 print('[COMPLETE] ten-training-repeat figure and tables',flush=True)
if __name__=='__main__':main()

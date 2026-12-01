#!/usr/bin/env python3
"""Paired, environment-signature-stratified BioProject cluster bootstrap CIs."""
from pathlib import Path
import csv,json
from collections import defaultdict
import numpy as np
BOOTSTRAPS=5000
SEED=314159

def add_intervals(summary,samples,groups,ids,truth,predictions):
 rng=np.random.default_rng(SEED);design={};weights={};panels={}
 for panel in ('canonical','challenging','all'):
  chosen=[i for i,s in enumerate(ids) if groups[s] in (('canonical','challenging') if panel=='all' else (panel,))]
  by_project=defaultdict(list)
  for i in chosen:by_project[samples[i]['source_bioproject_accession']].append(i)
  projects=sorted(by_project);strata=defaultdict(list)
  for j,project in enumerate(projects):strata[tuple(sorted({samples[i]['environment'] for i in by_project[project]}))].append(j)
  w=np.zeros((BOOTSTRAPS,len(projects)),dtype=np.float64)
  for signature,positions in sorted(strata.items()):
   draws=rng.integers(0,len(positions),size=(BOOTSTRAPS,len(positions)))
   for k,j in enumerate(positions):w[:,j]=(draws==k).sum(axis=1)
  assert np.all(w.sum(axis=1)==len(projects))
  panels[panel]=(projects,[by_project[p] for p in projects],sorted(set(truth[chosen])))
  weights[panel]=w
  design[panel]={'n_samples':len(chosen),'n_projects':len(projects),'projects':projects,'strata':{'|'.join(k):[projects[i] for i in v] for k,v in sorted(strata.items())},'singleton_strata':['|'.join(k) for k,v in sorted(strata.items()) if len(v)==1]}
 output=[];mapping={}
 for row in summary:
  method=row['method'];depth=int(row['depth']);panel=row['panel'];pred=predictions[(method,depth)]
  projects,member_ids,present=panels[panel];r=pred.shape[0];c=len(present)
  tp=np.zeros((len(projects),r,c));pc=np.zeros_like(tp);tc=np.zeros((len(projects),c))
  for j,members in enumerate(member_ids):
   yp=pred[:,members];yt=truth[members]
   for k,label in enumerate(present):
    pc[j,:,k]=(yp==label).sum(axis=1);tc[j,k]=(yt==label).sum();tp[j,:,k]=((yp==label)&(yt==label)[None,:]).sum(axis=1)
  denominator=tc.sum(axis=0)[None,:]+pc.sum(axis=0)
  point=np.divide(2*tp.sum(axis=0),denominator,out=np.zeros((r,c)),where=denominator>0).mean()
  if not np.isclose(point,float(row['macro_f1_observed_mean']),rtol=0,atol=1e-10):raise RuntimeError(f'Bootstrap point estimator differs: {method} {depth} {panel}')
  w=weights[panel]
  btp=np.einsum('bj,jrc->brc',w,tp,optimize=True)
  bden=np.einsum('bj,jrc->brc',w,pc,optimize=True)+(w@tc)[:,None,:]
  values=np.divide(2*btp,bden,out=np.zeros_like(btp),where=bden>0).mean(axis=(1,2))
  lower,upper=np.quantile(values,[.025,.975])
  record={'method':method,'panel':panel,'depth':depth,'macro_f1_observed_mean':float(point),'ci95_lower':float(lower),'ci95_upper':float(upper),'n_bioprojects':len(projects),'n_train_replicates':row['n_train_replicates'],'n_test_replicates':row['n_test_replicates'],'bootstrap_replicates':BOOTSTRAPS,'bootstrap_seed':SEED,'bootstrap_unit':'source_bioproject_accession','stratification':'project_environment_signature'}
  output.append(record);mapping[(method,panel,depth)]=record
 for row in summary:
  ci=mapping[(row['method'],row['panel'],int(row['depth']))];row['macro_f1_observed_ci95_lower']=ci['ci95_lower'];row['macro_f1_observed_ci95_upper']=ci['ci95_upper']
 return output,weights,design

def compute():
 from scoring import OUT,PANEL,CLASSES,read_tsv,write_tsv,digest
 summary=read_tsv(OUT/'summary.tsv')
 samples=read_tsv(PANEL/'packed_panel/samples.tsv');ids=[r['biosample_accession'] for r in samples]
 lookup={s:i for i,s in enumerate(ids)};labels={s:i for i,s in enumerate(CLASSES)}
 truth=np.array([labels[r['environment']] for r in samples])
 groups={r['biosample']:r['evaluation_panel'] for r in read_tsv((PANEL / "evaluation_groups.tsv" if (PANEL / "evaluation_groups.tsv").is_file() else Path(__file__).resolve().parents[1] / "metadata/evaluation_groups.tsv"))}
 dimensions={(r['method'],int(r['depth'])):(int(r['n_train_replicates']),int(r['n_test_replicates'])) for r in summary}
 predictions={k:np.full((nt*nv,len(ids)),-1,dtype=np.int8) for k,(nt,nv) in dimensions.items()}
 with (OUT/'predictions.tsv').open() as f:
  for row in csv.DictReader(f,delimiter='\t'):
   key=(row['method'],int(row['depth']));nt,nv=dimensions[key]
   i=(int(row['training_replicate'])-1)*nv+int(row['test_replicate'])-1;j=lookup[row['biosample_accession']]
   if predictions[key][i,j]!=-1:raise RuntimeError('Duplicate prediction')
   predictions[key][i,j]=labels[row['predicted_label']]
 if any((v<0).any() for v in predictions.values()):raise RuntimeError('Missing repeat/sample predictions')
 output,weights,design=add_intervals(summary,samples,groups,ids,truth,predictions)
 write_tsv(OUT/'confidence_intervals.tsv',output);write_tsv(OUT/'summary.tsv',summary)
 np.savez_compressed(OUT/'bioproject_bootstrap_weights.npz',**{k:v.astype(np.int16) for k,v in weights.items()})
 payload={'confidence_level':.95,'replicates':BOOTSTRAPS,'seed':SEED,'unit':'source_bioproject_accession','stratification':'joint environment-label signature within each panel','paired_across':'all methods and depths within each panel','estimator':'mean of separately scored training-repeat/test-repeat macro-F1 values, not F1 of probabilities ensembled over training repeats','training_repeats_resampled':False,'uncertainty':'external BioProject sampling conditional on the fitted ONT models and frozen read subsets','singleton_strata_limitation':'Between-project variability is not identifiable for environment signatures represented by a single BioProject; that project is retained in every draw.','panels':design,'sample_metadata_sha256':digest(PANEL/'packed_panel/samples.tsv'),'evaluation_groups_sha256':digest((PANEL / "evaluation_groups.tsv" if (PANEL / "evaluation_groups.tsv").is_file() else Path(__file__).resolve().parents[1] / "metadata/evaluation_groups.tsv")),'predictions_sha256':digest(OUT/'predictions.tsv'),'confidence_intervals_sha256':digest(OUT/'confidence_intervals.tsv'),'bootstrap_weights_sha256':digest(OUT/'bioproject_bootstrap_weights.npz'),'script_sha256':digest(__import__('pathlib').Path(__file__))}
 (OUT/'CI_COMPLETE.json').write_text(json.dumps(payload,indent=2)+'\n')
 print('[COMPLETE] 95% BioProject cluster bootstrap CIs',flush=True)
 return output
if __name__=='__main__':compute()

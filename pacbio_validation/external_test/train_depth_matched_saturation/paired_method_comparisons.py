#!/usr/bin/env python3
"""Paired method contrasts using the figure's saved BioProject bootstrap draws."""
import csv,json
from collections import defaultdict
import numpy as np
from matched_panel import MANIFEST, METADATA, evaluation_groups_path, evaluation_panels, ordered_samples
from scoring import OUT,CLASSES,read_tsv,write_tsv,digest

def main():
 manifest=json.loads((OUT/'CI_COMPLETE.json').read_text())
 metadata_key = 'fragment_manifest_sha256' if 'fragment_manifest_sha256' in manifest else 'sample_metadata_sha256'
 metadata_path = MANIFEST if metadata_key == 'fragment_manifest_sha256' else METADATA/'samples.tsv'
 groups_path = evaluation_groups_path()
 for field,path in [('predictions_sha256',OUT/'predictions.tsv'),('bootstrap_weights_sha256',OUT/'bioproject_bootstrap_weights.npz'),(metadata_key,metadata_path),('evaluation_groups_sha256',groups_path)]:
  if digest(path)!=manifest[field]:raise ValueError(f"Bootstrap input changed: {path}")
 summary=read_tsv(OUT/'summary.tsv');samples=ordered_samples(metadata_path)
 groups=evaluation_panels(samples)
 lookup={r['biosample_accession']:i for i,r in enumerate(samples)};labels={s:i for i,s in enumerate(CLASSES)}
 truth=np.array([labels[r['environment']] for r in samples])
 wanted={(r['method'],int(r['depth'])) for r in summary if r['panel']=='challenging'}
 dims={(r['method'],int(r['depth'])):(int(r['n_train_replicates']),int(r['n_test_replicates'])) for r in summary}
 predictions={k:np.full((dims[k][0]*dims[k][1],len(samples)),-1,dtype=np.int8) for k in wanted}
 with (OUT/'predictions.tsv').open() as f:
  for row in csv.DictReader(f,delimiter='\t'):
   key=(row['method'],int(row['depth']));nv=dims[key][1]
   predictions[key][(int(row['training_replicate'])-1)*nv+int(row['test_replicate'])-1,lookup[row['biosample_accession']]]=labels[row['predicted_label']]
 assert all((p>=0).all() for p in predictions.values())
 weights=np.load(OUT/'bioproject_bootstrap_weights.npz');draws={};points={}
 for row in summary:
  panel=row['panel'];depth=int(row['depth']);method=row['method']
  if panel=='all' or (panel=='typical' and depth!=5):continue
  projects=manifest['panels'][panel]['projects']
  members=[[i for i,s in enumerate(samples) if s['source_bioproject_accession']==project and groups[s['biosample_accession']]==panel] for project in projects]
  present=sorted(set(truth[[i for m in members for i in m]]));pred=predictions[(method,depth)];r=pred.shape[0];c=len(present)
  tp=np.zeros((len(projects),r,c));pc=np.zeros_like(tp);tc=np.zeros((len(projects),c))
  for j,ids in enumerate(members):
   yp=pred[:,ids];yt=truth[ids]
   for k,label in enumerate(present):
    pc[j,:,k]=(yp==label).sum(axis=1);tc[j,k]=(yt==label).sum();tp[j,:,k]=((yp==label)&(yt==label)[None,:]).sum(axis=1)
  w=weights[panel].astype(float);btp=np.einsum('bj,jrc->brc',w,tp,optimize=True)
  den=np.einsum('bj,jrc->brc',w,pc,optimize=True)+(w@tc)[:,None,:]
  values=np.divide(2*btp,den,out=np.zeros_like(btp),where=den>0).mean(axis=(1,2))
  lo,hi=np.quantile(values,[.025,.975]);assert np.allclose([lo,hi],[float(row['macro_f1_observed_ci95_lower']),float(row['macro_f1_observed_ci95_upper'])],atol=1e-10)
  key=(panel,depth,method);draws[key]=values;points[key]=float(row['macro_f1_observed_mean'])
 output=[];contrasts=[]
 for panel in ('typical','challenging'):
  depths=[5] if panel=='typical' else sorted({k[1] for k in points if k[0]==panel})
  a_methods=['evo2_abmil'] if panel=='typical' else ['evo2_abmil','gmm_soft_assignment']
  b_methods=['taxonomy_abmil_genus','xgb_family','enet_species']+(['gmm_soft_assignment'] if panel=='typical' else [])
  family=[]
  for depth in depths:
   for a in a_methods:
    for b in b_methods:
     ka=(panel,depth,a);kb=(panel,depth,b);delta=points[ka]-points[kb];d=draws[ka]-draws[kb];lo,hi=np.quantile(d,[.025,.975])
     record=dict(panel=panel,depth=depth,method_a=a,method_b=b,delta_macro_f1=delta,paired_ci95_lower=lo,paired_ci95_upper=hi,pointwise_positive=bool(lo>0),n_bootstraps=len(d))
     family.append((record,d));output.append(record);contrasts.append(d)
  # Approximate simultaneous bootstrap band over all prespecified contrasts in each question.
  radius=float(np.quantile(np.max(np.stack([abs(d-rec['delta_macro_f1']) for rec,d in family]),axis=0),.95))
  for rec,d in family:
   rec.update(family_n_comparisons=len(family),simultaneous_ci95_lower=rec['delta_macro_f1']-radius,simultaneous_ci95_upper=rec['delta_macro_f1']+radius,simultaneous_positive=bool(rec['delta_macro_f1']>radius))
 write_tsv(OUT/'paired_method_comparisons.tsv',output)
 np.savez_compressed(OUT/'paired_method_bootstrap_differences.npz',differences=np.stack(contrasts))
 payload=dict(bootstrap_manifest_sha256=digest(OUT/'CI_COMPLETE.json'),script_sha256=digest(__import__('pathlib').Path(__file__)),results_sha256=digest(OUT/'paired_method_comparisons.tsv'),definition='method_a minus method_b; same saved project bootstrap draws; each draw averages separately scored training/test evaluations',pointwise='95% percentile paired cluster bootstrap CI',simultaneous='95th percentile of bootstrap maximum absolute centered contrast error, separately over typical 4 contrasts and challenging 60 contrasts; approximate simultaneous bands',limitations=manifest['singleton_strata_limitation'],training_repeats_resampled=False)
 (OUT/'PAIRED_COMPARISONS_COMPLETE.json').write_text(json.dumps(payload,indent=2)+'\n')
 for rec in output:print(rec,flush=True)
if __name__=='__main__':main()

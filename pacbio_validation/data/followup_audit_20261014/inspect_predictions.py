#!/usr/bin/env python3
import csv,json,hashlib
from collections import Counter,defaultdict
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2];BASE=ROOT/'pacbio_validation';PRED=BASE/'external_test/train_depth_matched_saturation/predictions.tsv'
def read(p):return list(csv.DictReader(p.open(),delimiter='\t'))
def write(name,rows):
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
samples=read(BASE/'external_test/packed_panel/samples.tsv');lookup={r['biosample_accession']:r for r in samples};polar_projects={'PRJEB66156','PRJEB41592','PRJEB52171','PRJEB58071','PRJEB67368'};polar={r['biosample_accession'] for r in samples if r['source_bioproject_accession'] in polar_projects};herschel='SAMEA114493751'
full=[];counts=defaultdict(Counter);n=Counter();single=defaultdict(Counter)
with PRED.open() as f:
 for r in csv.DictReader(f,delimiter='\t'):
  s=r['biosample_accession']
  if s not in polar:continue
  depth=int(r['depth']);key=(r['method'],depth,'Herschel' if s==herschel else 'Fram_Strait_20')
  counts[key][r['predicted_label']]+=1;n[key]+=1
  single[(r['method'],depth,s)][r['predicted_label']]+=1
  if depth==2000:full.append(dict(method=r['method'],biosample=s,bioproject=lookup[s]['source_bioproject_accession'],original_panel=r['evaluation_panel'],true_label=r['true_label'],predicted_label=r['predicted_label'],prob_marine=r['prob_Marine'],correct=r['predicted_label']==r['true_label']))
write('polar_marine_full2000_predictions.tsv',full)
summary=[]
for (method,depth,group),c in sorted(counts.items()):
 summary.append(dict(method=method,depth=depth,group=group,n_samples=1 if group=='Herschel' else len(polar)-1,n_prediction_evaluations=n[(method,depth,group)],correct_marine=c['Marine'],accuracy=c['Marine']/n[(method,depth,group)],predicted_label_counts=json.dumps(c,sort_keys=True)))
write('polar_marine_matched_depth_accuracy.tsv',summary)
per_sample=[]
for (method,depth,s),c in sorted(single.items()):per_sample.append(dict(method=method,depth=depth,biosample=s,bioproject=lookup[s]['source_bioproject_accession'],n_evaluations=sum(c.values()),fraction_predicted_marine=c['Marine']/sum(c.values()),predicted_label_counts=json.dumps(c,sort_keys=True)))
write('polar_marine_per_sample_repeated_predictions.tsv',per_sample)
for method in sorted({x['method'] for x in full}):
 h=next(x for x in full if x['method']==method and x['biosample']==herschel);f=[x for x in full if x['method']==method and x['biosample']!=herschel]
 print(method,'HERSCHEL',h['predicted_label'],round(float(h['prob_marine']),4),'FRAM_CORRECT',sum(x['correct'] for x in f),'/',len(f),'ERRORS',Counter(x['predicted_label'] for x in f if not x['correct']))
for x in summary:
 if x['depth']==5:print('MATCHED5',x)
(OUT/'PREDICTION_AUDIT.json').write_text(json.dumps(dict(source=str(PRED.relative_to(ROOT)),source_sha256=hashlib.sha256(PRED.read_bytes()).hexdigest(),polar_biosamples=len(polar),estimator='same-depth ONT fold/seed ensemble within each training repeat; errors evaluated against Marine, not against canonical/challenging; depth<2000 includes 10 training x10 test repeats',labels_modified=False),indent=2)+'\n')

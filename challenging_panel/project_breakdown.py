#!/usr/bin/env python3
"""Summarize the final external panel's predictions by source BioProject."""
from __future__ import annotations
import csv, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
from common import ENVIRONMENTS

PROJECT=Path(__file__).resolve().parents[3]
PACKAGE=Path(__file__).resolve().parents[1]
OUT=PROJECT/'embedding_results/method_benchmark_data_20260503/analyses/challenging_panel_current_v1'
TABLES=PROJECT/'manuscript/tables'
META=PACKAGE/'metadata/outer_panel_project_descriptions.tsv'
PANEL=PACKAGE/'metadata/outer_panel_samples.tsv'
SUMMARY=TABLES/'challenging_panel_current.tsv'
ABBR=dict(zip(ENVIRONMENTS,('F','G','M','S','W')))
METHODS=(
 ('Family XGB','xgb_family'),('Species elastic net','enet_species'),
 ('Species ABMIL','taxonomy_abmil_species'),('Genus ABMIL','taxonomy_abmil_genus'),('K-means XGB','kmeans_xgb'),
 ('K-means LDA','kmeans_lda'),('Anchor allocation','gmm_anchor'),
 ('ABMIL (3 seeds)','evo2_abmil_3seed'),('ABMIL (10 seeds)','evo2_abmil_10seed'))

def read(path):
 with path.open(newline='') as f:return list(csv.DictReader(f,delimiter='\t'))
def write(path,rows):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def format_count(numerator,denominator):
 value=numerator/denominator
 return str(int(value)) if numerator%denominator==0 else f'{value:.2f}'
def cell_text(correct,wrong,n_reps,n_samples):
 text=f'{format_count(correct,n_reps)}/{n_samples}'
 items=[f'{ABBR[label]}{format_count(wrong.get(label,0),n_reps)}' for label in ENVIRONMENTS if wrong.get(label,0)]
 return text+(' ('+','.join(items)+')' if items else '')
def latex_escape(text):
 return (text.replace('\\','\\textbackslash{}').replace('&','\\&').replace('%','\\%')
             .replace('_','\\_').replace('#','\\#'))

def main():
 panel=read(PANEL);descriptions=read(META);summary={r['method']:r for r in read(SUMMARY)}
 project_rows=defaultdict(list)
 for row in panel:project_rows[row['source_bioproject_accession']].append(row)
 meta={r['source_bioproject_accession']:r for r in descriptions}
 if len(panel)!=50 or len(project_rows)!=15 or set(meta)!=set(project_rows):raise RuntimeError('Panel/metadata mismatch')
 for project,rows in project_rows.items():
  if len({r['environment'] for r in rows})!=1 or meta[project]['environment']!=rows[0]['environment']:
   raise RuntimeError(f'Label mismatch: {project}')
 ordered_projects=[r['source_bioproject_accession'] for r in descriptions]
 sample_ids={r['biosample_accession'] for r in panel}
 sample_meta={r['biosample_accession']:r for r in panel}
 source_hashes={};predictions={}
 for display,directory in METHODS:
  if directory=='kmeans_lda':continue
  path=OUT/directory/'ensemble/predictions.tsv';source_hashes[str(path)]=sha(path)
  rows=read(path)
  if len(rows)!=50 or {r['biosample_accession'] for r in rows}!=sample_ids:raise RuntimeError(directory)
  for r in rows:
   m=sample_meta[r['biosample_accession']]
   if r['true_label']!=m['environment'] or r['source_bioproject_accession']!=m['source_bioproject_accession']:
    raise RuntimeError(f'Sample identity mismatch: {directory}')
  predictions[directory]=[{r['biosample_accession']:r['predicted_label'] for r in rows}]
 lda=[]
 for rep in range(1,10):
  fold_probs=[]
  for fold in range(1,7):
   path=OUT/'kmeans_lda/members'/f'member_fold{fold:02d}_seed{rep:02d}'/'predictions.tsv'
   source_hashes[str(path)]=sha(path)
   rows=read(path)
   if len(rows)!=50 or {r['biosample_accession'] for r in rows}!=sample_ids:raise RuntimeError(f'LDA member {fold}/{rep}')
   fold_probs.append({r['biosample_accession']:np.array([float(r[f'prob_{label}']) for label in ENVIRONMENTS]) for r in rows})
  guesses={}
  for sample in sample_ids:
   probs=np.mean([fold[sample] for fold in fold_probs],axis=0)
   guesses[sample]=ENVIRONMENTS[int(np.argmax(probs))]
  lda.append(guesses)
 predictions['kmeans_lda']=lda
 labels=[sample_meta[s]['environment'] for s in sorted(sample_ids)]
 for display,directory in METHODS:
  reps=predictions[directory]
  scores=[f1_score(labels,[pred[s] for s in sorted(sample_ids)],labels=list(ENVIRONMENTS),average='macro') for pred in reps]
  expected=float(next(r['panel_macro_f1'] for r in summary.values() if r['display']==display or (display=='Anchor allocation' and r['display']=='GMM anchors') or (display=='ABMIL (3 seeds)' and r['display']=='Evo2 ABMIL') or (display=='ABMIL (10 seeds)' and r['display']=='Evo2 ABMIL 10 seeds')))
  if abs(float(np.mean(scores))-expected)>1e-10:raise RuntimeError(f'Macro F1 parity failed: {display} {np.mean(scores)} != {expected}')
 wide=[];long=[];lda_predictions=[]
 for project in ordered_projects:
  samples=project_rows[project];label=samples[0]['environment'];out={'BioProject':project,'Label':label,'Metadata':meta[project]['metadata_description'],'n_samples':len(samples)}
  for display,directory in METHODS:
   reps=predictions[directory];correct=0;wrong=Counter()
   for rep_index,pred in enumerate(reps,1):
    for s in samples:
     guess=pred[s['biosample_accession']]
     if guess==label:correct+=1
     else:wrong[guess]+=1
     if directory=='kmeans_lda':lda_predictions.append({'replication':rep_index,'biosample_accession':s['biosample_accession'],'source_bioproject_accession':project,'true_label':label,'predicted_label':guess})
   n_reps=len(reps);n=len(samples)
   if correct+sum(wrong.values())!=n*n_reps:raise RuntimeError(f'Count parity: {project} {directory}')
   out[display]=cell_text(correct,wrong,n_reps,n)
   long.append({'source_bioproject_accession':project,'environment':label,'metadata_description':meta[project]['metadata_description'],
                'method':display,'method_slug':directory,'n_samples':n,'n_protocol_replications':n_reps,
                'correct_sum_across_replications':correct,'correct_mean_per_replication':correct/n_reps,
                **{f'wrong_{ABBR[c]}_sum':wrong.get(c,0) for c in ENVIRONMENTS},
                **{f'wrong_{ABBR[c]}_mean':wrong.get(c,0)/n_reps for c in ENVIRONMENTS},
                'display':out[display]})
  wide.append(out)
 TABLES.mkdir(parents=True,exist_ok=True)
 wide_path=TABLES/'challenging_panel_by_bioproject_current.tsv'
 long_path=TABLES/'challenging_panel_by_bioproject_counts_current.tsv'
 lda_path=TABLES/'challenging_panel_lda_replication_predictions_current.tsv'
 tex_path=TABLES/'challenging_panel_by_bioproject_current.tex'
 write(wide_path,wide);write(long_path,long);write(lda_path,lda_predictions)
 header=['BioProject','Label','Metadata']+[m[0] for m in METHODS]
 lines=[r'\begin{landscape}',r'\begin{table}[p]',r'\centering',
        r'\caption{Independent challenging-label panel predictions by BioProject. Entries are correctly classified samples / total samples; parentheses give counts predicted as other environments.}',
        r'\label{tab:challenge_projects_current}',r'{\fontsize{6.0}{7.2}\selectfont',
        r'\setlength{\tabcolsep}{1.2pt}',r'\renewcommand{\arraystretch}{1.08}',
        r'\begin{tabular}{@{}p{0.75in}p{0.62in}p{1.30in}*{9}{p{0.64in}}@{}}',r'\hline',
        r'\multicolumn{3}{c}{Project and source metadata} & \multicolumn{4}{c}{Taxonomy} & \multicolumn{5}{c}{Evo2 embedding}\\',
        ' & '.join(latex_escape(x) for x in header)+r'\\',r'\hline']
 for row in wide:
  lines.append(' & '.join(latex_escape(str(row[col])) for col in header)+r'\\')
 lines += [r'\hline',r'\end{tabular}}',r'\par\vspace{0.4em}',
           r'{\footnotesize F, freshwater; G, gut; M, marine; S, soil; W, wastewater. Project descriptions are abbreviated from the curated metadata in the prior manuscript. Non-LDA entries are integer counts from the final 50-sample panel predictions. K-means LDA entries average counts across nine separately scored protocol replications and may be fractional; displayed means are rounded to two decimals. The 10-seed Evo2 ABMIL column is an ensemble-size sensitivity analysis.}',
           r'\end{table}',r'\end{landscape}','']
 tex_path.write_text('\n'.join(lines))
 audit={'n_projects':15,'n_samples':50,'methods':[m[1] for m in METHODS],
        'class_order':list(ENVIRONMENTS),'lda_protocol_replications':9,
        'display_rule':'correct and wrong counts mean over independently scored protocol replications; LDA means rounded to two decimals',
        'metadata_source':'Curated descriptions transcribed from manuscript/main.tex historical BioProject table; labels verified against frozen panel manifest',
        'source_sha256':{'panel_manifest':sha(PANEL),'project_descriptions':sha(META),'external_summary':sha(SUMMARY),**source_hashes},
        'output_sha256':{str(p):sha(p) for p in (wide_path,long_path,lda_path,tex_path)},
        'script_sha256':sha(Path(__file__))}
 audit_path=TABLES/'challenging_panel_by_bioproject_current.json'
 audit_path.write_text(json.dumps(audit,indent=2,sort_keys=True)+'\n')
 print(json.dumps({'n_projects':15,'n_methods':len(METHODS),'n_lda_predictions':len(lda_predictions),'table':str(wide_path),'tex':str(tex_path)},indent=2))
if __name__=='__main__':main()

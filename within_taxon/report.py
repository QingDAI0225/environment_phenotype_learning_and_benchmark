"""Audit and plot within-taxon exact-taxid environment probes."""
from pathlib import Path
import sys,json,csv
from collections import defaultdict, Counter
import gzip
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from run import ROOT,HERE,OUT,CLEAN,N_PERM,read,write,sha,dump
import plotting as plot_style
from plotting import COLORS,MARKERS,plot_null

def report(allow_partial=False):
 dest=Path(__import__('os').environ.get('WITHIN_TAXON_REPORT',str(CLEAN/'manuscript_outputs/within_taxon')));dest.mkdir(exist_ok=True)
 groups=read(OUT/'groups.tsv');records={g['taxid']:dict(cohort=g['cohort'],taxid=g['taxid'],taxon_name=g['taxon_name'],conditioning='exact_taxid',rank=g['rank'],chance=1/int(g['n_environments'])) for g in groups}
 globals_=[];tests=[];counts={};coverage=[];checks={};plan_signatures={};null_records=[];observed_by_rep={};warnings=Counter()
 expected_protocol=sha(OUT/'PROTOCOL.json')
 prep=json.loads((OUT/'PREPARE_COMPLETE.json').read_text())
 for name,h in prep['outputs'].items():assert sha(OUT/name)==h
 maps=json.loads((OUT/'maps.json').read_text());maps_audit=json.loads((OUT/'MAPS_COMPLETE.json').read_text())
 assert maps_audit['complete'] and sha(OUT/'maps.json')==maps_audit['maps_sha256'] and len(maps)==N_PERM
 assert len({tuple(sorted(m['mapping'].items())) for m in maps})==N_PERM
 for m in maps:assert Counter(m['mapping'].values())==maps_audit['project_counts']
 for rep in ['evo2','tnf']:
  observed_path=OUT/'units'/rep/'0000/taxon_scores.tsv'
  observed=read(observed_path);assert len(observed)==9
  observed_by_rep[rep]=observed
  if rep=='evo2':
   coverage.extend({k:r[k] for k in ['permutation','taxid','environments','n_environments','train_n','test_n','n_outer_splits']} for r in observed)
  for r in observed:
   records[r['taxid']][f'{rep}_accuracy']=float(r['balanced_accuracy'])
   records[r['taxid']][f'{rep}_macro_f1']=float(r['macro_f1'])
  values=[];positive=[];per_taxon=defaultdict(list)
  for i in range(1,N_PERM+1):
   unit=OUT/'units'/rep/f'{i:04d}'
   if not (unit/'COMPLETE.json').exists():
    if allow_partial:continue
    raise RuntimeError(f'Missing result: {unit}')
   done=json.loads((unit/'COMPLETE.json').read_text());assert done['complete'] and done['n_taxa']==9
   assert done['convergence_warnings']==0,f'Unresolved optimizer convergence: {unit}'
   assert done['permutation']==i and done['representation']==rep and done['protocol_sha256']==expected_protocol
   warnings[rep]+=done['convergence_warnings']
   for name,h in done['outputs'].items():assert sha(unit/name)==h
   checks[f'{rep}/{i}']=sha(unit/'COMPLETE.json')
   rows=read(unit/'taxon_scores.tsv');assert {r['taxid'] for r in rows}==set(records) and len(rows)==9
   null_records.extend(rows)
   v=[float(r['improvement']) for r in rows];values.append(np.mean(v));positive.append(np.mean(np.array(v)>0))
   globals_.append(dict(representation=rep,permutation=i,mean_ba_improvement=float(np.mean(v)),fraction_taxa_above_chance=float(np.mean(np.array(v)>0)),mean_normalized_improvement=float(np.mean([float(r['normalized_improvement']) for r in rows])),median_normalized_improvement=float(np.median([float(r['normalized_improvement']) for r in rows])),mean_macro_f1_improvement=float(np.mean([float(r['macro_f1'])-float(r['chance']) for r in rows]))))
   sig={r['taxid']:tuple(r[k] for k in ['environments','n_environments','train_n','test_n','n_outer_splits']) for r in rows}
   if rep=='evo2':plan_signatures[i]=sig
   elif i in plan_signatures:assert sig==plan_signatures[i],f'Paired eligibility differs at map {i}'
   for r in rows:
    assert int(r['n_environments'])>=3 and int(r['n_outer_splits'])>=3
    assert (int(r['train_n']),int(r['test_n'])) in [(70,30),(35,15),(20,10),(10,5)]
    per_taxon[r['taxid']].append(float(r['improvement']))
    if rep=='evo2':coverage.append({k:r[k] for k in ['permutation','taxid','environments','n_environments','train_n','test_n','n_outer_splits']})
  counts[rep]=len(values)
  if not values:raise RuntimeError('No completed permutations yet')
  obs=float(np.mean([float(r['improvement']) for r in observed]));frac=float(np.mean([float(r['improvement'])>0 for r in observed]));values=np.asarray(values)
  tests.append(dict(representation=rep,observed=obs,null_mean=float(values.mean()),null_q95=float(np.quantile(values,.95)),n_null_ge_observed=int(np.sum(values>=obs)),n_permutations=len(values),one_sided_p=float((1+np.sum(values>=obs))/(1+len(values))),positive=sum(float(r['improvement'])>0 for r in observed),above_chance_p=float((1+np.sum(np.asarray(positive)>=frac))/(1+len(values)))))
  for tid in records:records[tid][f'{rep}_null_accuracy']=float(np.mean(per_taxon[tid]))
  checks[f'{rep}/observed']=sha(observed_path)
 if not allow_partial:assert set(counts.values())=={N_PERM}
 rows=list(records.values());write(dest/'per_taxon_results.tsv',rows);write(dest/'global_null.tsv',globals_);write(dest/'global_test.tsv',tests);write(dest/'per_map_plan_coverage.tsv',coverage)
 write_extended(dest,globals_,observed_by_rep,null_records,coverage,warnings,maps_audit)
 complete=draw(rows,globals_,tests,counts,dest)
 dump(dest/'FIGURE_AUDIT.json',dict(complete=complete,n_taxa=9,n_permutations=counts,tests=tests,unit_completion_sha256=checks,protocol_sha256=sha(OUT/'PROTOCOL.json'),script_sha256=sha(__file__)))
 dump(dest/'REPORT_AUDIT.json',dict(complete=complete,n_taxa=9,n_permutations=counts,tests=tests,unit_completion_sha256=checks,convergence_warnings=dict(warnings),numerical_function_sha256=json.loads((HERE/'NUMERICAL_FUNCTIONS.json').read_text()),table_sha256={p.name:sha(p) for p in dest.glob('*.tsv')},per_taxon_null_sha256=sha(dest/'per_taxon_null.tsv.gz')))
 print(json.dumps(tests,indent=2))



def draw(rows,globals_,tests,counts,dest):
 plot_style.GROUPS=(('exact_taxid','F','Exact family taxid'),('exact_taxid','G','Exact genus taxid'),('exact_taxid','S','Exact species taxid'))
 MARKERS.update({('exact_taxid',rank):'o' for rank in ('F','G','S')})
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
 fig=plt.figure(figsize=(14,7.4));gs=fig.add_gridspec(2,2,width_ratios=[1.23,1],hspace=.70,wspace=.35)
 ax=fig.add_subplot(gs[:,0]);plot_style.panel_a(ax,rows,'accuracy')
 xmin=min(-.20,*[r[f'{rep}_accuracy']-r['chance'] for r in rows for rep in ['evo2','tnf']]);xmax=max(.43,*[r[f'{rep}_accuracy']-r['chance']+.04 for r in rows for rep in ['evo2','tnf']]);ax.set_xlim(xmin,xmax)
 ax.set_title('A   Held-out BioProject accuracy by exact-taxid group',loc='left',fontsize=11,fontweight='bold',pad=15)
 ax.set_xlabel('Mean balanced accuracy improvement over 1/K')
 ax.get_legend().remove()
 handles=[Line2D([],[],marker='o',ls='',color=color,label=name) for name,color in [('Evo2 embedding',COLORS['evo2']),('TNF',COLORS['tnf']),('Evo2 permutation null','#737D87'),('TNF permutation null','#AEB7C0')]]
 fig.legend(handles=handles,loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.52,.005),fontsize=9)
 for idx,t in enumerate(tests):
  rep=t['representation'];axis=fig.add_subplot(gs[idx,1]);values=np.array([r['mean_ba_improvement'] for r in globals_ if r['representation']==rep])
  plot_null(axis,values,t['observed'],t['null_q95'],COLORS[rep],f'{"BC"[idx]}   {"Evo2" if rep=="evo2" else "TNF"}: joint BioProject-label null',t['one_sided_p'],t['positive'],t['above_chance_p'])
  axis.set_xlabel('Mean balanced accuracy improvement over 1/K',fontsize=9)
 fig.subplots_adjust(left=.19,right=.98,top=.93,bottom=.14)
 partial=any(n!=N_PERM for n in counts.values())
 if partial:fig.suptitle(f'Preliminary: Evo2 {counts["evo2"]}, TNF {counts["tnf"]} / {N_PERM} permutations',fontsize=10,color='#6B737C',y=.995)
 stem='within_taxon_accuracy_abc_current'+('_preview' if partial else '')
 for ext in ['png','pdf','svg']:fig.savefig(dest/f'{stem}.{ext}',dpi=240)
 plt.close(fig)
 return not partial

def write_extended(dest,global_rows,observed_by_rep,null_records,coverage,warnings,maps_audit):
 summaries=[]
 for rep,observed in observed_by_rep.items():
  metrics=dict(mean_ba_improvement=np.mean([float(r['improvement']) for r in observed]),fraction_taxa_above_chance=np.mean([float(r['improvement'])>0 for r in observed]),mean_normalized_improvement=np.mean([float(r['normalized_improvement']) for r in observed]),median_normalized_improvement=np.median([float(r['normalized_improvement']) for r in observed]),mean_macro_f1_improvement=np.mean([float(r['macro_f1'])-float(r['chance']) for r in observed]))
  for metric,value in metrics.items():
   null=np.array([r[metric] for r in global_rows if r['representation']==rep]);n=int(np.sum(null>=value))
   summaries.append(dict(representation=rep,statistic=metric,observed=float(value),null_mean=float(null.mean()),null_q025=float(np.quantile(null,.025)),null_q975=float(np.quantile(null,.975)),null_q95=float(np.quantile(null,.95)),n_null_ge_observed=n,n_permutations=len(null),one_sided_p=(n+1)/(len(null)+1)))
 write(dest/'summary_statistics.tsv',summaries)
 with gzip.open(dest/'per_taxon_null.tsv.gz','wt',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(null_records[0]),delimiter='\t');writer.writeheader();writer.writerows(null_records)
 metadata=read(HERE/'inputs/group_metadata.tsv');write(dest/'group_metadata.tsv',metadata)
 ranges=[]
 for g in metadata:
  rs=[r for r in coverage if r['taxid']==g['taxid']];rec=dict(taxid=g['taxid'],taxon_name=g['taxon_name'],n_maps=len(rs))
  for k in ['n_environments','train_n','test_n','n_outer_splits']:rec[k+'_min']=min(int(r[k]) for r in rs);rec[k+'_max']=max(int(r[k]) for r in rs)
  rec['environment_sets']='; '.join(sorted({r['environments'] for r in rs}));ranges.append(rec)
 write(dest/'coverage_summary.tsv',ranges)
 pool=read(OUT/'candidate_read_pool.tsv');n_accepted=maps_audit['n_permutations'];n_rejected=maps_audit['n_rejected']
 import itertools
 support={g['taxid']:{k:set() for k in ['read','sample','project']} for g in metadata}
 for r in pool:
  s=support[r['taxid']];s['read'].add((r['biosample_accession'],r['read_id']));s['sample'].add(r['biosample_accession']);s['project'].add(r['source_bioproject_accession'])
 pairs=list(itertools.combinations(support,2));overlap={k:sum(bool(support[a][k]&support[b][k]) for a,b in pairs) for k in ['read','sample','project']}
 dump(dest/'DESIGN.json',dict(n_groups=len(metadata),n_unique_candidate_reads=len(pool),n_candidate_biosamples=len({r['biosample_accession'] for r in pool}),n_candidate_projects=len({r['source_bioproject_accession'] for r in pool}),group_pairs=len(pairs),pairs_sharing_reads=overlap['read'],pairs_sharing_biosamples=overlap['sample'],pairs_sharing_projects=overlap['project'],n_accepted_maps=n_accepted,n_rejected_maps=n_rejected,n_distinct_proposals=n_accepted+n_rejected,acceptance_fraction=n_accepted/(n_accepted+n_rejected),convergence_warnings=dict(warnings),read_budgets=dict(Counter(g['train_reads_per_environment']+'/'+g['test_reads_per_environment'] for g in metadata))))

def plot_cached():
 dest=Path(__import__('os').environ.get('WITHIN_TAXON_REPORT',str(CLEAN/'manuscript_outputs/within_taxon')))
 audit=json.loads((dest/'REPORT_AUDIT.json').read_text())
 assert audit['complete'] and set(audit['n_permutations'].values())=={5000}
 for name,h in audit['table_sha256'].items():assert sha(dest/name)==h
 records=read(dest/'per_taxon_results.tsv')
 for row in records:
  for k in list(row):
   if k=='chance' or k.startswith('evo2_') or k.startswith('tnf_'):row[k]=float(row[k])
 null=read(dest/'global_null.tsv')
 for row in null:row['mean_ba_improvement']=float(row['mean_ba_improvement'])
 tests=read(dest/'global_test.tsv')
 for row in tests:
  for k in list(row):
   if k!='representation':row[k]=int(row[k]) if k in {'positive','n_permutations','n_null_ge_observed'} else float(row[k])
 draw(records,null,tests,audit['n_permutations'],dest)
 dump(dest/'PLOT_AUDIT.json',dict(complete=True,script_sha256=sha(__file__),table_sha256=audit['table_sha256'],figure_sha256={f'within_taxon_accuracy_abc_current.{ext}':sha(dest/f'within_taxon_accuracy_abc_current.{ext}') for ext in ['png','pdf','svg']}))

if __name__=='__main__':
 if '--plot-only' in sys.argv:plot_cached()
 else:report('--allow-partial' in sys.argv)

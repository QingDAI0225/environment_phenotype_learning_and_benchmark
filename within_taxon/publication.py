"""Export manuscript within-taxon tables and figures from accepted result tables."""
from pathlib import Path
import json,shutil,csv,hashlib
PACKAGE=Path(__file__).resolve().parents[1]
DATA=PACKAGE/'manuscript_outputs/within_taxon'
TABLES=PACKAGE/'manuscript_outputs/tables'
FIGURES=PACKAGE/'manuscript_outputs/figures'
def read(p):
 with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def export_tables():
 TABLES.mkdir(exist_ok=True);FIGURES.mkdir(exist_ok=True)
 for src,name in [('per_taxon_results.tsv','within_taxon_null_per_taxon_current.tsv'),('summary_statistics.tsv','within_taxon_null_performance_current.tsv'),('group_metadata.tsv','within_taxon_group_metadata_current.tsv')]:shutil.copy2(DATA/src,TABLES/name)
 rows=read(DATA/'group_metadata.tsv')
 tex=[r'\begin{tabular}{lrllrrr}',r'\hline',r'Taxon & Taxid & Rank & Environments & Train/test per env. & BioSamples & BioProjects \\',r'\hline']
 for r in rows:tex.append(' & '.join([r['taxon_name'],r['taxid'],r['rank'],r['environments'].replace('Freshwater','FW').replace('Wastewater','WW'),r['train_reads_per_environment']+'/'+r['test_reads_per_environment'],r['n_biosamples'],r['n_projects']])+r' \\')
 tex.extend([r'\hline',r'\end{tabular}'])
 (TABLES/'within_taxon_group_metadata_current.tex').write_text('\n'.join(tex)+'\n')
 stats=read(DATA/'summary_statistics.tsv');tex=[r'\begin{tabular}{llrrr}',r'\hline',r'Representation & Summary & Observed & Null mean & One-sided $P$ \\',r'\hline']
 for r in stats:tex.append(' & '.join([{'evo2':'Evo2','tnf':'TNF'}[r['representation']],r['statistic'].replace('_',r'\_'),f"{float(r['observed']):.4f}",f"{float(r['null_mean']):.4f}",f"{float(r['one_sided_p']):.4g}"])+r' \\')
 tex.extend([r'\hline',r'\end{tabular}']);(TABLES/'within_taxon_null_performance_current.tex').write_text('\n'.join(tex)+'\n')
 outputs=[TABLES/n for n in ['within_taxon_null_per_taxon_current.tsv','within_taxon_null_performance_current.tsv','within_taxon_group_metadata_current.tsv','within_taxon_group_metadata_current.tex','within_taxon_null_performance_current.tex']]
 (TABLES/'within_taxon_null_performance_current.json').write_text(json.dumps(dict(complete=True,n_groups=9,n_methods=2,n_permutations=5000,outputs={p.name:sha(p) for p in outputs}),indent=2)+'\n')
 for ext in ['png','pdf','svg']:shutil.copy2(DATA/f'within_taxon_accuracy_abc_current.{ext}',FIGURES/f'within_taxon_accuracy_abc_current.{ext}')
 shutil.copy2(DATA/'per_taxon_results.tsv',FIGURES/'within_taxon_accuracy_abc_current.tsv')
 (FIGURES/'within_taxon_accuracy_abc_current.json').write_text(json.dumps(dict(complete=True,n_groups=9,n_permutations=5000,data_sha256=sha(DATA/'per_taxon_results.tsv'),global_test_sha256=sha(DATA/'global_test.tsv')),indent=2)+'\n')
 print('Exported within-taxon manuscript outputs for 9 exact-taxid groups.')
if __name__=='__main__':export_tables()

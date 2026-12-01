"""Export within-taxon tables for the supplementary material."""
from pathlib import Path
import csv
PACKAGE=Path(__file__).resolve().parents[1]
DATA=PACKAGE/'results/within_taxon'
TABLES=PACKAGE/'results/tables'
def read(p):
 with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
def export_tables():
 TABLES.mkdir(exist_ok=True)
 rows=read(DATA/'group_metadata.tsv')
 tex=[r'\begin{tabular}{lrllrrr}',r'\hline',r'Taxon & Taxid & Rank & Environments & Train/test per env. & BioSamples & BioProjects \\',r'\hline']
 for r in rows:tex.append(' & '.join([r['taxon_name'],r['taxid'],r['rank'],r['environments'].replace('Freshwater','FW').replace('Wastewater','WW'),r['train_reads_per_environment']+'/'+r['test_reads_per_environment'],r['n_biosamples'],r['n_projects']])+r' \\')
 tex.extend([r'\hline',r'\end{tabular}'])
 (TABLES/'within_taxon_groups.tex').write_text('\n'.join(tex)+'\n')
 stats=read(DATA/'summary_statistics.tsv');tex=[r'\begin{tabular}{llrrr}',r'\hline',r'Representation & Summary & Observed & Null mean & One-sided $P$ \\',r'\hline']
 for r in stats:tex.append(' & '.join([{'evo2':'Evo2','tnf':'TNF'}[r['representation']],r['statistic'].replace('_',r'\_'),f"{float(r['observed']):.4f}",f"{float(r['null_mean']):.4f}",f"{float(r['one_sided_p']):.4g}"])+r' \\')
 tex.extend([r'\hline',r'\end{tabular}']);(TABLES/'within_taxon_summary.tex').write_text('\n'.join(tex)+'\n')
 print('Exported tables for 9 exact-taxid groups.')
if __name__=='__main__':export_tables()

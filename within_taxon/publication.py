"""Export within-taxon tables for the supplementary material."""
from pathlib import Path
import argparse
import csv
import sys
PACKAGE=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from within_taxon.paths import report_directory
TABLES=PACKAGE/'results/tables'
def read(p):
 with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
def export_tables(output=TABLES):
 data=report_directory()
 rows=read(data/'group_metadata.tsv')
 stats=read(data/'summary_statistics.tsv')
 output.mkdir(parents=True,exist_ok=True)
 tex=[r'\begin{tabular}{lrllrrr}',r'\hline',r'Taxon & Taxid & Rank & Environments & Train/test per env. & BioSamples & BioProjects \\',r'\hline']
 for r in rows:tex.append(' & '.join([r['taxon_name'],r['taxid'],r['rank'],r['environments'].replace('Freshwater','FW').replace('Wastewater','WW'),r['train_reads_per_environment']+'/'+r['test_reads_per_environment'],r['n_biosamples'],r['n_projects']])+r' \\')
 tex.extend([r'\hline',r'\end{tabular}'])
 (output/'within_taxon_groups.tex').write_text('\n'.join(tex)+'\n')
 tex=[r'\begin{tabular}{llrrr}',r'\hline',r'Representation & Summary & Observed & Null mean & One-sided $P$ \\',r'\hline']
 for r in stats:tex.append(' & '.join([{'evo2':'Evo2','tnf':'TNF'}[r['representation']],r['statistic'].replace('_',r'\_'),f"{float(r['observed']):.4f}",f"{float(r['null_mean']):.4f}",f"{float(r['one_sided_p']):.4g}"])+r' \\')
 tex.extend([r'\hline',r'\end{tabular}']);(output/'within_taxon_summary.tex').write_text('\n'.join(tex)+'\n')
 print(f'Exported within-taxon tables to {output}')
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--output-dir',type=Path,default=TABLES)
 export_tables(parser.parse_args().output_dir)

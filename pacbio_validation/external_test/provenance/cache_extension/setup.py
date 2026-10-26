#!/usr/bin/env python3
import csv,json,hashlib
from pathlib import Path
ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[5])));BASE=ROOT/'pacbio_validation';OLD=BASE/'external_test';OUT=Path(__file__).resolve().parent
NEW=('SAMN39834442','SAMN41942391')
def rows(p):return list(csv.DictReader(p.open(),delimiter='\t'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,r):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
def tsv(p,r):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(r[0]),delimiter='\t');w.writeheader();w.writerows(r)
reg={r['biosample']:r for r in rows(BASE/'data/screen_20261005/final_confirmed_samples.tsv')};core=rows(ROOT/'git_export/metagenomic_environment_benchmark/metadata/core_samples.tsv')
oldmanifest=rows(OLD/'taxonomy/kraken2_frag4000_biosample_manifest.tsv');oldids={r['biosample_accession'] for r in oldmanifest};manifest=[];emb=[]
for i,s in enumerate(NEW,1):
 r=reg[s];assert s not in oldids and r['bioproject'] not in {x['source_bioproject_accession'] for x in core}
 fasta=BASE/'sampled_fragments'/f"{r['run']}.fragments.fasta";summary=json.loads((BASE/'sampled_fragments'/f"{r['run']}.summary.json").read_text());assert summary['reads_selected']==2000
 seqs=[];current=''
 for line in fasta.read_text().splitlines():
  if line.startswith('>'):
   if current:seqs.append(current)
   current=''
  else:current+=line
 if current:seqs.append(current)
 assert len(seqs)==2000 and all(len(x)==4000 for x in seqs)
 manifest.append(dict(task_id=i,panel='challenging',environment=r['environment'].capitalize(),biosample_accession=s,benchmark_project_id=r['bioproject'],source_bioproject_accession=r['bioproject'],run_accession=r['run'],input_fasta=str(fasta),input_fasta_sha256=sha(fasta),report_path=str(OUT/'taxonomy/reports'/f'{s}.report.tsv'),classification_path=str(OUT/'taxonomy/classifications'/f'{s}.kraken.tsv.gz')))
 emb.append(dict(run_accession=r['run'],biosample_accession=s,fasta_path=str(fasta)))
for sub in ['taxonomy/reports','taxonomy/classifications','taxonomy/complete','taxonomy/tmp','slurm_logs','embedding','packed_panel','test_time_saturation','train_depth_matched_saturation']: (OUT/sub).mkdir(parents=True,exist_ok=True)
tsv(OUT/'taxonomy/kraken2_frag4000_biosample_manifest.tsv',manifest);tsv(OUT/'embedding/selected_runs_input.tsv',emb)
groups=rows(OLD/'evaluation_groups.tsv');moves={'SAMEA114493751':'challenging','SAMN61046828':'canonical','SAMEA122182863':'canonical'}
for r in groups:
 if r['biosample'] in moves:r['evaluation_panel']=moves[r['biosample']]
for s in NEW:
 r=reg[s];groups.append(dict(biosample=s,run=r['run'],bioproject=r['bioproject'],environment=r['environment'],source_panel='challenging',evaluation_panel='challenging',specimen_type='not_wastewater',sample_title=r['sample_title'],isolation_source=r['isolation_source']))
assert len(groups)==150 and len({r['biosample'] for r in groups})==150
assert sum(r['evaluation_panel']=='canonical' for r in groups)==48 and sum(r['evaluation_panel']=='challenging' for r in groups)==85
tsv(OUT/'evaluation_groups.tsv',groups)
plan=dict(n_prediction_samples=150,n_evaluation_samples=133,n_reused_prediction_samples=148,n_new_prediction_samples=2,moves=moves,new_samples=manifest,mineral2_included=False,copper_seawater='retain_canonical',old_predictions_sha256=sha(OLD/'train_depth_matched_saturation/predictions.tsv'),original_groups_sha256=sha(OLD/'evaluation_groups.tsv'),new_groups_sha256=sha(OUT/'evaluation_groups.tsv'))
(OUT/'PLAN.json').write_text(json.dumps(plan,indent=2)+'\n')
# Keep the original Kraken command and reference; only task manifest/output root changes.
s=(OLD/'kraken2_array.slurm').read_text().replace('OUT="${ROOT}/pacbio_validation/external_test"','OUT="${ROOT}/pacbio_validation/external_test/revision_20261014"').replace('/external_test/slurm_logs/','/external_test/revision_20261014/slurm_logs/').replace('pacbioK2','pacbioNewK2')
(OUT/'kraken2_array.slurm').write_text(s)
s=(OLD/'embed_array.slurm').read_text().replace('OUT="$ROOT/pacbio_validation/external_test"','OUT="$ROOT/pacbio_validation/external_test/revision_20261014"').replace('/external_test/slurm_logs/','/external_test/revision_20261014/slurm_logs/').replace('export EVO2_CACHE_ROOT="$OUT/evo2_cache"','export EVO2_CACHE_ROOT="$ROOT/pacbio_validation/external_test/evo2_cache"').replace('SIF="$OUT/container/evo2_7b_light.sif"','SIF="$ROOT/pacbio_validation/external_test/container/evo2_7b_light.sif"').replace('( cd "$OUT/container"','( cd "$ROOT/pacbio_validation/external_test/container"').replace('pacbioEvo2','pacbioNewEvo2')
s=s.replace(chr(34)+'$OUT/container/evo2_7b_light.sif.sha256'+chr(34),chr(34)+'$ROOT/pacbio_validation/external_test/container/evo2_7b_light.sif.sha256'+chr(34))
(OUT/'embed_array.slurm').write_text(s)
print('Prepared 2 new samples; old 148 predictions and grouping are untouched.')

#!/usr/bin/env python3
import csv,json,hashlib,xml.etree.ElementTree as E
from pathlib import Path
from collections import Counter
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2];BASE=ROOT/'pacbio_validation';SCREEN=BASE/'data/screen_20261005'
def read(p):return list(csv.DictReader(p.open(),delimiter='\t'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,rows):
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
reg=read(SCREEN/'final_confirmed_samples.tsv');selected={x['biosample']:x for x in read(BASE/'data/panel_20_per_environment/selected_biosamples.tsv')};status={x['run']:x for x in read(BASE/'sampled_fragments/processing_status.tsv')};final={x['run']:x for x in read(SCREEN/'final_all_sample_decisions.tsv')}
source_rows=read(BASE/'data/ncbi_snapshot_20261005/all_runs_screen_audit.tsv');forest_runs={x['biosample']:x for x in source_rows if x['bioproject']=='PRJEB108436'}
forest=[]
for i in range(58,65):
 s=f'SAMEA1221828{i}';xml=OUT/'raw'/f'{s}.xml';root=E.fromstring(xml.read_bytes());sample=root.find('.//SAMPLE');attrs={x.findtext('TAG'):x.findtext('VALUE') for x in root.findall('.//SAMPLE_ATTRIBUTE')};dn=next(x for x in root.findall('.//SAMPLE_ATTRIBUTE') if x.findtext('TAG')=='depth');title=root.findtext('.//TITLE');run=forest_runs[s]['run'];old=final.get(run,{})
 if i in [59,60,61]:context='single_soil_horizon';proposal='canonical';note='Single naturally occurring soil horizon; no added material or incubation documented in available registration.'
 elif i==58:context='litter_horizon';proposal='keep_challenging';note='Forest-floor litter is a different specimen from bulk organic/mineral soil; no chemical treatment asserted.'
 else:context='pooled_horizons';proposal='keep_challenging_pending_user_pooling_preference';note='Registration explicitly says pool; physical-soil versus DNA/library pooling stage is not specified. No chemical treatment or foreign additive asserted.'
 forest.append(dict(bioproject='PRJEB108436',biosample=s,run=run,alias=sample.get('alias'),title=title,depth=attrs['depth'],depth_unit=dn.findtext('UNITS'),specimen_context=context,archived_panel=old.get('panel','screened_out_before_panel'),proposed_panel=proposal,already_selected=s in selected,processing_state=status.get(run,{}).get('status','not_processed'),reason=note,source_url=f'https://www.ebi.ac.uk/ena/browser/api/xml/{s}',source_sha256=sha(xml)))
write('forest_horizon_comparison.tsv',forest)
proof=json.loads((OUT/'mineral2_read_prefix_check.json').read_text());assert proof['result']=='passes_read_count_and_length' and proof['qualifying_reads']==2000
filereport=read(OUT/'raw/ERR17228982_filereport.tsv')[0];assert filereport['library_strategy']=='WGS' and filereport['library_source']=='METAGENOMIC' and 'ccsreads' in filereport['submitted_ftp']
soil=[]
for x in reg:
 if x['panel']=='canonical' and x['environment']=='soil':soil.append(dict(bioproject=x['bioproject'],biosample=x['biosample'],run=x['run'],source=x['sample_title'],decision='retain_canonical_under_user_soil_rule',technical_eligibility='previously_confirmed',processing_state=status[x['run']]['status'],already_selected=x['biosample'] in selected,evidence=x['reason']))
soil.append(dict(bioproject='PRJEB108436',biosample='SAMEA122182861',run='ERR17228982',source='Mineral2 single forest-soil horizon; 250-450 mm',decision='additional_eligible_canonical',technical_eligibility='WGS+METAGENOMIC; original ccsreads filename; directly observed 2000 reads >=4000nt',processing_state='not_downloaded_or_sampled',already_selected=False,evidence='Initial mean-read-length exclusion was overly restrictive: mean 3734nt, but 2000 qualifying reads observed among 6484 streamed records.'))
assert len(soil)==5 and len({x['bioproject'] for x in soil})==3
write('canonical_soil_retained_and_additional.tsv',soil)
queue=[]
for x in read(SCREEN/'final_all_sample_decisions.tsv'):
 if x['environment']=='soil' and x['panel']=='canonical' and x['decision']!='confirmed':
  note=x['reason'];decision=x['decision']
  if x['bioproject']=='PRJNA1404836':note='Fresh experiment is WGS/METAGENOMIC with rice-field BioSample, original CCS read header and qualifying count already verified. Same BioSample alias is a published Methanoperedens genome; unselected whole-community library versus genome-recruited reads remains unresolved. Do not count as newly eligible.'
  queue.append(dict(bioproject=x['bioproject'],biosample=x['biosample'],run=x['run'],status=decision,count_as_additional=False,reason=note))
write('canonical_soil_remaining_candidates.tsv',queue)
reserves=[]
for x in reg:
 if x['panel']=='canonical' and x['biosample'] not in selected and status[x['run']]['status']=='ready':
  reserves.append(dict(environment=x['environment'],bioproject=x['bioproject'],biosample=x['biosample'],run=x['run'],source_panel=x['panel'],processing_state='ready',scope='previously_confirmed_source_register_not_a_new_grouping_adjudication',source_title=x['source_title'],sample_title=x['sample_title']))
write('previously_confirmed_ready_unselected.tsv',reserves)
# Preserve the complete soil initial-screen inventory, including historical and low-length runs.
audit=[]
for d in ['ncbi_snapshot_20261005','ncbi_rescue_broad_20261005','ncbi_soil_organism_rescue_20261005']:
 p=BASE/'data'/d/'all_runs_screen_audit.tsv'
 for x in read(p):
  if x['environment']=='soil':audit.append(dict(snapshot=d,**x,final_register_decision=final.get(x['run'],{}).get('decision','not_in_final_register'),new_recheck='newly_eligible' if x['run']=='ERR17228982' else 'no_new_acceptance_assigned'))
write('initial_soil_screen_inventory.tsv',audit)
payload=dict(date='2026-10-14',rules=dict(marine_depth='No surface-only or numeric-depth requirement under user clarification; polar geography is a separate existing criterion.',soil='Direct soil, including agricultural soil, is eligible; known deliberate additions, enrichment or synthetic mixtures fail canonical. Ordinary extraction is not an ecological treatment.',forest_pools='No user answer yet; provisional recommendation keeps pooled horizons challenging. Existing labels were not changed.'),new_eligible_canonical_soil_biosamples=1,new_eligible_canonical_soil_projects=0,canonical_soil_if_added=dict(biosamples=5,bioprojects=3),full_download_completed_for_new_candidate=False,source_labels_or_predictions_modified=False,forest_horizon_counts=dict(Counter(x['specimen_context'] for x in forest)),source_hashes={str(p.relative_to(ROOT)):sha(p) for p in [BASE/'data/panel_20_per_environment/selected_biosamples.tsv',BASE/'external_test/evaluation_groups.tsv',SCREEN/'final_confirmed_samples.tsv',BASE/'sampled_fragments/processing_status.tsv']},outputs={n:sha(OUT/n) for n in ['forest_horizon_comparison.tsv','canonical_soil_retained_and_additional.tsv','canonical_soil_remaining_candidates.tsv','previously_confirmed_ready_unselected.tsv','initial_soil_screen_inventory.tsv','mineral2_read_prefix_check.json']})
(OUT/'RECHECK_COMPLETE.json').write_text(json.dumps(payload,indent=2)+'\n')
print('Forest: 3 single soil horizons, 1 litter horizon, 3 pooled conditions. New eligible canonical soil: 1 BioSample, 0 new BioProjects. Proposed soil total: 5 / 3.')
if __name__=='__main__':pass

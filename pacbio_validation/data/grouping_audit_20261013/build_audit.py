#!/usr/bin/env python3
"""Metadata-only grouping review; does not alter frozen labels or use predictions."""
import csv,hashlib,json,re,xml.etree.ElementTree as E
from pathlib import Path
from collections import Counter
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
SCREEN=ROOT/'pacbio_validation/data/screen_20261005'
SELECTED=ROOT/'pacbio_validation/data/panel_20_per_environment/selected_biosamples.tsv'
GROUPS=ROOT/'pacbio_validation/external_test/evaluation_groups.tsv'
def read(p):return list(csv.DictReader(p.open(),delimiter='\t'))
def write(name,rows):
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
metadata={r['biosample']:r for r in read(SCREEN/'download_sample_metadata.tsv')}
selected={r['biosample']:r for r in read(SELECTED)};groups={r['biosample']:r for r in read(GROUPS)}
# Decisions follow evidence and stated criteria, independently of model outcomes.
decisions=[
 ('SAMEA114493751','confirmed_rule_conflict','challenging','Arctic surface seawater; polar geography takes precedence over surface depth under the existing polar-marine rule.','2 m; latitude 69.5751 N; longitude -138.9515; Herschel Island.','https://www.ebi.ac.uk/ena/browser/api/xml/SAMEA114493751'),
 ('SAMN40517306','rule_definition_required','pending_marine_layer_definition','Marine label supported. A 75-m lower-photic-layer sample cannot be described as near-surface; epipelagic and surface must not be equated.','75 m; Med-OCT2021-75m; primary paper identifies lower photic layer.','https://pmc.ncbi.nlm.nih.gov/articles/PMC12379486/'),
 ('SAMN49011031','insufficient_grouping_evidence','pending','Oceanic water supported; depth absent. Station name alone cannot establish a surface-water sample.','BioSample has oceanic water and ALOHA/NPSG descriptions, but no depth attribute.','https://www.ncbi.nlm.nih.gov/biosample/SAMN49011031'),
 ('SAMN29384519','rule_definition_required','pending_marine_layer_definition','Marine water-column label supported; canonical surface eligibility depends on an explicit common water-layer rule.','45 m in sample registration; source study describes water-column samples and deep chlorophyll maximum sampling.','https://pmc.ncbi.nlm.nih.gov/articles/PMC9765425/'),
 ('SAMEA122182859','insufficient_grouping_evidence','provisional_canonical_or_pending_strict_untreated_rule','Direct forest organic horizon is supported. No affirmative treatment-history evidence or linked primary protocol was found; lack of a treatment field does not prove untreated status.','Organic sample shotgun genomics; forest soil; 50-150 mm (units are present in fresh ENA XML).','https://www.ebi.ac.uk/ena/browser/api/xml/SAMEA122182859'),
 ('SAMEA122182860','insufficient_grouping_evidence','provisional_canonical_or_pending_strict_untreated_rule','Direct forest mineral horizon is supported. Same treatment-history limitation as organic-horizon sample.','Mineral1 sample shotgun genomics; forest soil; 150-250 mm.','https://www.ebi.ac.uk/ena/browser/api/xml/SAMEA122182860'),
 ('SAMEA118770165','confirmed_rule_conflict','challenging_if_natural_soil_required','Agricultural field soil conflicts with a natural-soil-only canonical definition. Direct environmental DNA does not establish a natural, unmanaged site.','Source paper explicitly describes an agricultural field in Oxfordshire; ERR15289804 is the soil HiFi run.','https://pmc.ncbi.nlm.nih.gov/articles/PMC13087279/'),
 ('SAMEA120139550','confirmed_rule_conflict','challenging_if_natural_soil_required','Tunnel-cultivated crop-row soil conflicts with a natural-soil-only canonical definition.','Soil sample between two rows of salad crops in a tunnel farming setup; cultivated environmental medium.','https://www.ebi.ac.uk/ena/browser/api/xml/SAMEA120139550'),
 ('SAMN61046828','confirmed_classifier_error','canonical_under_host_only_rule_or_pending_uniform_intervention_rule','Host is human. Original nonhuman_host reason is a punctuation-normalization bug. FMT status can support challenging only under a declared intervention rule applied to all human samples.','host=Homo. Sapiens; title=post-FMT1; description=post-FMT 074; source=Human Gut.','https://www.ebi.ac.uk/ena/browser/api/xml/SAMN61046828'),
 ('SAMEA122182863','composite_specimen_evidence_supported','challenging_if_composite_specimens_are_defined_as_boundary','Original title explicitly identifies a litter+organic+mineral1 pool. This supports composite-horizon status, not treatment. Biological disturbance cannot be inferred from the pool alone.','Litter, organic and mineral1 pool shotgun genomics; 0-250 mm; same forest site/date as two canonical horizons.','https://www.ebi.ac.uk/ena/browser/api/xml/SAMEA122182863'),
 ('SAMN48507310','additional_context_review','pending_control_collection_context','Seawater material is supported; relation to a copper-panel flow-through experiment needs specimen-level clarification before calling it an ordinary untreated field control. No copper exposure is asserted from study membership alone.','Registration says seawater collected from area of copper panel suspension; paper describes copper panels in a continuous-flow trough and seawater from the same area.','https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2025.1661535/full'),
 ('SAMN20775162','additional_intervention_rule_review','pending_if_intervention_is_a_challenge_criterion','Canonical human stool from a live-biotherapeutic trial containing baseline and post-treatment samples; this accession has not been assigned a treatment timepoint in this audit.','One of two selected PRJNA754443 BioSamples. Paper includes pretreatment baseline and four-week post-LBP stool; per-accession mapping still needed.','https://pmc.ncbi.nlm.nih.gov/articles/PMC9176275/'),
 ('SAMN20775167','additional_intervention_rule_review','pending_if_intervention_is_a_challenge_criterion','Same consistency issue as SAMN20775162; do not infer an individual treatment timepoint from project membership.','Second selected PRJNA754443 BioSample; specimen-level baseline/treatment mapping not resolved.','https://pmc.ncbi.nlm.nih.gov/articles/PMC9176275/'),
]
rows=[]
for sample,status,action,reason,evidence,url in decisions:
 s=selected[sample];m=metadata[sample];g=groups[sample]
 raw=OUT/'raw'/f'{sample}.txt';root=E.fromstring(raw.read_bytes());attrs={x.findtext('TAG'):x.findtext('VALUE') for x in root.findall('.//SAMPLE_ATTRIBUTE')}
 depthnode=next((x for x in root.findall('.//SAMPLE_ATTRIBUTE') if x.findtext('TAG')=='depth'),None)
 rows.append(dict(biosample=sample,bioproject=s['bioproject'],environment=s['environment'],original_panel=g['evaluation_panel'],original_panel_reason=m['screen_panel_reason'],audit_scope='user_flagged' if len(rows)<10 else 'additional_consistency_check',audit_status=status,recommended_action=action,reason=reason,evidence=evidence,evidence_url=url,current_ena_title=root.findtext('.//TITLE',''),current_ena_depth=attrs.get('depth',''),current_ena_depth_units=depthnode.findtext('UNITS','') if depthnode is not None else '',current_ena_host=attrs.get('host',''),raw_xml_sha256=sha(raw)))
write('targeted_grouping_review.tsv',rows)
by_sample={r['biosample']:r for r in rows}
scan=[]
for s in selected.values():
 sample=s['biosample'];m=metadata[sample];r=by_sample.get(sample)
 scan.append(dict(biosample=sample,bioproject=s['bioproject'],environment=s['environment'],evaluation_panel=groups[sample]['evaluation_panel'],source_screen_reason=m['screen_panel_reason'],audit_scope=r['audit_scope'] if r else 'archived_metadata_consistency_scan_only',audit_status=r['audit_status'] if r else 'not_individually_readjudicated',recommended_action=r['recommended_action'] if r else 'no_action_assigned',host=m['host'],sample_name=m['sample_name'],sample_description=m['sample_description'],depth_as_archived=m['depth_as_submitted']))
write('selected_148_metadata_scan.tsv',scan)
related=[dict(bioproject=m['bioproject'],biosample=m['biosample'],selected=m['biosample'] in selected,original_panel=m['panel'],original_reason=m['screen_panel_reason'],host=m['host'],sample_name=m['sample_name'],sample_description=m['sample_description']) for m in metadata.values() if m['environment']=='gut' and m['panel']=='challenging' and 'homo' in re.sub(r'[^a-z]+',' ',m['host'].lower())]
write('human_host_typo_affected_register.tsv',related)
# Preserve exact project/sample evidence; do not load model predictions.
extract=[]
for item in json.loads((OUT/'fetch_manifest.json').read_text()):
 a=item['accession'];f=OUT/'raw'/f'{a}.txt'
 if not f.exists() or a.startswith('PMC') or a=='soil_paper_search':continue
 root=E.fromstring(f.read_bytes())
 extract.append(dict(accession=a,title=root.findtext('.//TITLE',''),description=root.findtext('.//DESCRIPTION',''),attributes=json.dumps([{k:x.findtext(k,'') for k in ('TAG','VALUE','UNITS')} for x in root.findall('.//SAMPLE_ATTRIBUTE')],ensure_ascii=False),url=item['url'],sha256=item['sha256']))
write('fresh_ena_metadata.tsv',extract)
manifest=dict(audit_date='2026-10-13',frozen_labels_modified=False,predictions_used=False,targeted_user_samples=10,additional_selected_samples=3,selected_metadata_scan=148,selected_not_individually_readjudicated=135,source_hashes={str(p.relative_to(ROOT)):sha(p) for p in [SELECTED,GROUPS,SCREEN/'download_sample_metadata.tsv',SCREEN/'final_confirmed_samples.tsv',ROOT/'pacbio_validation/build_candidate_tables.py',ROOT/'pacbio_validation/build_final_confirmed_register.py',ROOT/'pacbio_validation/external_test/build_evaluation_groups.py']},outputs={n:sha(OUT/n) for n in ['targeted_grouping_review.tsv','selected_148_metadata_scan.tsv','human_host_typo_affected_register.tsv','fresh_ena_metadata.tsv']},target_status_counts=dict(Counter(r['audit_status'] for r in rows[:10])),remaining_uncertainty='Water-layer definition, forest-soil treatment history, intervention criteria and treatment mapping, and copper-associated seawater collection context remain unresolved. No unresolved sample is automatically relabeled challenging.')
(OUT/'AUDIT_COMPLETE.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest['target_status_counts'],indent=2));print('Original labels/predictions unchanged; 13 targeted rows and 148-row metadata scan written.')
if __name__=='__main__':pass

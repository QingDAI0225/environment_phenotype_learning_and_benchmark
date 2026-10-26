#!/usr/bin/env python3
"""Reuse original pack/subset preparation with a three-sample input-count adapter.
Two additions plus one cached sample used only for a prediction compatibility check.
"""
import csv,hashlib,importlib.util,inspect,json
from pathlib import Path
ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[5])));OLD=ROOT/'pacbio_validation/external_test';OUT=Path(__file__).resolve().parent;ADD=OUT/'additions_panel'
GUARD='SAMN20775162'
def rows(p):return list(csv.DictReader(p.open(),delimiter='\t'))
def write(p,r):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(r[0]),delimiter='\t');w.writeheader();w.writerows(r)
def module(name,p):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def adapted_main(m,changes):
 source=inspect.getsource(m.main);assert '148' in source
 adapted=source.replace('148','3');(ADD/(m.__name__+'_adapted_main.py')).write_text(adapted)
 m.__dict__.update(changes);exec(compile(adapted,str(ADD/(m.__name__+'_adapted_main.py')),'exec'),m.__dict__);m.main()
manifest=rows(OUT/'taxonomy/kraken2_frag4000_biosample_manifest.tsv');guard=next(r for r in rows(OLD/'taxonomy/kraken2_frag4000_biosample_manifest.tsv') if r['biosample_accession']==GUARD);manifest.append(guard)
write(ADD/'taxonomy/kraken2_frag4000_biosample_manifest.tsv',manifest)
emb=ADD/'embedding_sources';emb.mkdir(parents=True,exist_ok=True)
for r in manifest:
 s=r['biosample_accession'];run=r['run_accession'];origin=(OLD if s==GUARD else OUT)/'embedding/blocks20_mlp_l3/frag4000_pacbio2000/output_batch32'/run
 assert (origin/'packed_sample_matrix/complete.json').is_file(),origin
 link=emb/run
 if not link.exists():link.symlink_to(origin,target_is_directory=True)
 for sub,key in [('reports','report_path'),('classifications','classification_path')]:
  dest=ADD/'taxonomy'/sub/Path(r[key]).name;dest.parent.mkdir(parents=True,exist_ok=True)
  if not dest.exists():dest.symlink_to(r[key])
pack=module('original_pack',OLD/'pack_embeddings.py')
adapted_main(pack,dict(MANIFEST=ADD/'taxonomy/kraken2_frag4000_biosample_manifest.tsv',EMBEDDINGS=emb,PACKED=ADD/'packed_panel'))
prep=module('original_subsets',OLD/'test_time_saturation/prepare.py')
adapted_main(prep,dict(PANEL=ADD,OUT=ADD/'test_time_saturation',MANIFEST=ADD/'taxonomy/kraken2_frag4000_biosample_manifest.tsv'))
import numpy as np
meta=rows(ADD/'packed_panel/samples.tsv');newids=[r['biosample_accession'] for r in meta if r['biosample_accession']!=GUARD];assert set(newids)=={'SAMN39834442','SAMN41942391'}
oldmeta=rows(OLD/'packed_panel/samples.tsv');gi=next(i for i,r in enumerate(oldmeta) if r['biosample_accession']==GUARD);ai=next(i for i,r in enumerate(meta) if r['biosample_accession']==GUARD)
with np.load(OLD/'test_time_saturation/subset_indices.npz') as a,np.load(ADD/'test_time_saturation/subset_indices.npz') as b:assert np.array_equal(a['indices'][:,gi],b['indices'][:,ai])
oldemb=np.load(OLD/'packed_panel/embeddings.npy',mmap_mode='r');newemb=np.load(ADD/'packed_panel/embeddings.npy',mmap_mode='r');assert np.array_equal(oldemb[gi],newemb[ai])
combined=oldmeta+[r for r in meta if r['biosample_accession']!=GUARD]
for i,r in enumerate(combined):r['sample_index']=i
write(OUT/'packed_panel/samples.tsv',combined)
(ADD/'PREPARE_COMPLETE.json').write_text(json.dumps(dict(guard=GUARD,new_samples=newids,guard_embedding_exact=True,guard_subset_indices_exact=True,adapters='Original main functions unchanged except hardcoded sample count 148 -> 3; original helpers and L2/subsample rules reused.',original_pack_sha256=hashlib.sha256((OLD/'pack_embeddings.py').read_bytes()).hexdigest(),original_subset_sha256=hashlib.sha256((OLD/'test_time_saturation/prepare.py').read_bytes()).hexdigest()),indent=2)+'\n')
print('[COMPLETE] two additions prepared; cached compatibility sample matches exactly',flush=True)

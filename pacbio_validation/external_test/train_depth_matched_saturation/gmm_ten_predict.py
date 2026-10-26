#!/usr/bin/env python3
"""Refit archived GMM configurations with original packed inputs and stable memberships."""
import argparse,csv,hashlib,json,pickle,sys
from pathlib import Path
import numpy as np
ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[5])));OUT=Path(__file__).resolve().parent;PANEL=OUT.parent
ANALYSES=ROOT/'embedding_results/method_benchmark_data_20260503/analyses'
BASE=ANALYSES/'gmm_anchor_training_ten_model_v3';PACKED=ANALYSES/'gmm_anchor_deterministic_v1/assets/packed'
sys.path.insert(0,str(BASE/'code_snapshot/gmm_anchor_reproduction'))
import run as original
from sklearn.decomposition import PCA
CLASSES=tuple(original.ENVIRONMENTS)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
    return h.hexdigest()
def rows(p):
    with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--depth',type=int,required=True);ap.add_argument('--fold',type=int,required=True);ap.add_argument('--train-rep',type=int,choices=range(1,11),required=True);a=ap.parse_args()
    src=BASE/'results/gmm_anchor'/f'depth_{a.depth:04d}'/f'train_rep_{a.train_rep:02d}'/f'outer_fold_{a.fold:02d}'
    marker=json.loads((src/'COMPLETE.json').read_text());identity=marker['identity']
    for name in ('selected_candidate.json','outer_predictions.tsv'):assert sha(src/name)==marker['artifacts'][name]
    for path,expected in identity['implementation'].items():assert sha(Path(path))==expected
    gate=json.loads((OUT/'TEN_PACKED_INPUT_AUDIT.json').read_text())
    for name,record in gate.items():
        p=Path(name);st=p.stat();assert st.st_size==record['size'] and st.st_mtime_ns==record['mtime_ns'],f'Input changed: {p}'
    assert sha(PACKED/'COMPLETE.json')==identity['inputs'][str(PACKED/'COMPLETE.json')]
    matrix=np.load(PACKED/'embeddings.npy',mmap_mode='r');metadata=rows(PACKED/'samples.tsv')
    index=next(Path(p) for p in identity['inputs'] if p.endswith('core_run_index_subset.tsv'));assert sha(index)==identity['inputs'][str(index)]
    core={r['biosample_accession']:r for r in rows(index)}
    _,train,test,_=original.resolve_splits(metadata,a.fold)
    frozen=ANALYSES/'abmil_reconstructed_index_parity_v1/frozen_inputs'/('subsets_2000.tsv' if a.depth==2000 else 'subsets_nine.tsv')
    assert sha(frozen)==identity['inputs'][str(frozen)]
    subsets=original.read_ids(frozen,a.depth,set(core))
    work,reduced,selected_ids=original.depth_matrix(matrix,metadata,subsets,core,{r['biosample_accession'] for r in train},a.depth,a.train_rep)
    lookup={r['biosample_accession']:r for r in reduced};fit=[lookup[r['biosample_accession']] for r in train];testrows=[lookup[r['biosample_accession']] for r in test]
    if a.depth==2000:
        cache=ANALYSES/'gmm_anchor_deterministic_v1/assets/pca_cache'/f'outer_fold_{a.fold:02d}'/'outer_refit'
        transformed,_=original.load_pca_cache_by_hash(cache)
        data=np.load(cache/'pca.npz');pca=PCA(n_components=256)
        pca.components_=data['components'];pca.mean_=data['mean'];pca.explained_variance_=data['explained_variance'];pca.n_features_in_=4096;pca.n_components_=256
    else:
        pca,transformed=original.fit_pca_bags(work,fit,testrows,256,50000,original.stable_seed('anchor_outer_pca',a.fold))
    config=json.loads((src/'selected_candidate.json').read_text())
    candidate=original.Candidate(**{k:config[k] for k in original.Candidate.__dataclass_fields__})
    samples=rows(PANEL/'packed_panel/samples.tsv');ids=[r['biosample_accession'] for r in samples]
    with np.load(PANEL/'test_time_saturation/subset_indices.npz') as f:
        assert f['sample_ids'].astype(str).tolist()==ids
        inds=(f['indices'][[i for i,d in enumerate(f['depths']) if int(d)==a.depth],:,:a.depth].astype(np.int32) if a.depth<2000 else np.broadcast_to(np.arange(2000),(1,148,2000)))
    pb=np.load(PANEL/'packed_panel/embeddings.npy',mmap_mode='r')
    projected=[pca.transform(np.asarray(pb[i])).astype(np.float32)[:,:candidate.pca_dim] for i in range(148)]
    results=np.zeros((3,len(inds),148,5),dtype=np.float32);ont_probs=[];models=[]
    seeds=identity['seeds']
    for k,seed in enumerate(seeds):
        model=original.fit_gmm(transformed,fit,candidate.pca_dim,candidate.n_anchors,100000,500,original.stable_seed('outer_gmm',a.fold,candidate.pca_dim,candidate.n_anchors,seed))
        fitx=original.stable_memberships(transformed,fit,candidate.pca_dim,model)
        transform,classifier=original.fit_downstream_classifier(fitx,original.labels(train),candidate,1e-6,original.stable_seed('outer_anchor_downstream_classifier',a.fold,candidate.pca_dim,candidate.n_anchors,seed))
        if a.depth==2000:testx=original.stable_memberships(transformed,testrows,candidate.pca_dim,model)
        else:
            testx=np.vstack([original.stable_read_membership(transformed[int(lookup[r['biosample_accession']]['sample_index'])][[i for i,rid in enumerate(selected_ids[r['biosample_accession']]) if rid in subsets[(1,r['biosample_accession'])]],:candidate.pca_dim],model) for r in test])
        ont_probs.append(original.downstream_probabilities(transform,classifier,testx))
        for rep in range(len(inds)):
            x=np.vstack([original.stable_read_membership(projected[i][inds[rep,i]],model) for i in range(148)])
            results[k,rep]=original.downstream_probabilities(transform,classifier,x)
        models.append((model,transform,classifier))
    ref={r['sample_id']:r for r in rows(src/'outer_predictions.tsv') if int(r['replicate'])==1}
    expected=np.array([[float(ref[r['biosample_accession']][f'prob_{c}']) for c in CLASSES] for r in test])
    error=float(np.abs(np.mean(ont_probs,axis=0)-expected).max())
    if error>1e-5:raise RuntimeError(f'GMM ONT parity failed: {error}')
    assert np.isfinite(results).all() and np.allclose(results.sum(-1),1,atol=1e-5)
    target=OUT/'ten_train_repeats/gmm_anchor'/f'depth_{a.depth:04d}'/f'train_rep_{a.train_rep:02d}'/f'outer_fold_{a.fold:02d}';target.mkdir(parents=True,exist_ok=True)
    p=target/'probabilities.npz';np.savez_compressed(p,probabilities=results,sample_ids=np.array(ids))
    with (target/'fitted_model.pkl').open('wb') as f:pickle.dump((pca,candidate,models),f,pickle.HIGHEST_PROTOCOL)
    (target/'COMPLETE.json').write_text(json.dumps({'source':str(src),'source_selected_sha256':sha(src/'selected_candidate.json'),'training_replicate':a.train_rep,'parity_max_abs_error':error,'probabilities_sha256':sha(p),'model_sha256':sha(target/'fitted_model.pkl'),'script_sha256':sha(Path(__file__)),'python':sys.executable},indent=2)+'\n')
    print('[COMPLETE]',a.depth,a.train_rep,a.fold,'parity',error,flush=True)
if __name__=='__main__':main()

#!/usr/bin/env python3
"""Fit the selected ONT GMM at each read depth and predict the PacBio subsets."""
import argparse,csv,hashlib,json,pickle,sys
from pathlib import Path
import numpy as np
ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[5])));OUT=ROOT / "pacbio_validation/external_test/train_depth_matched_saturation";PANEL=OUT.parent
ANALYSES=ROOT/'embedding_results/method_benchmark_data_20260503/analyses'
BASE=ANALYSES/'ont_gmm_matched_depth';PACKED=ANALYSES/'ont_gmm_full_depth/assets/packed'
sys.path.insert(0,str(Path(__file__).resolve().parents[3] / 'gmm_soft_assignment/depth_models'))
import run_matched as original
CLASSES=tuple(original.ENVIRONMENTS)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
    return h.hexdigest()
def rows(p):
    with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--depth',type=int,required=True);ap.add_argument('--fold',type=int,required=True);ap.add_argument('--train-rep',type=int,choices=range(1,11),required=True);ap.add_argument('--run-index', type=Path);ap.add_argument('--subset-manifest',type=Path);ap.add_argument('--packed-dir',type=Path,default=PACKED);ap.add_argument('--model-dir',type=Path);a=ap.parse_args()
    src=BASE/'results/gmm_soft_assignment'/f'depth_{a.depth:04d}'/f'train_rep_{a.train_rep:02d}'/f'outer_fold_{a.fold:02d}'
    src=a.model_dir or src
    marker=json.loads((src/'COMPLETE.json').read_text());identity=marker['identity']
    for name in ('selected_candidate.json','outer_predictions.tsv'):assert sha(src/name)==marker['artifacts'][name]
    matrix,metadata=original.packed_inputs(argparse.Namespace(packed_dir=a.packed_dir))
    index = a.run_index
    if index is None:
        index = Path(__import__("os").environ.get("RUN_INDEX", ROOT / "core_run_index.tsv"))
    if not index.is_file() or sha(index) not in identity["inputs"].values():
        raise ValueError("Pass the index used to train the ONT model with --run-index")
    core={r['biosample_accession']:r for r in rows(index)}
    _,train,test,_=original.resolve_splits(metadata,a.fold)
    frozen=a.subset_manifest or ANALYSES/'ont_read_subsets'/('subsets_2000.tsv' if a.depth==2000 else 'subsets_nine.tsv')
    subsets={}
    if a.depth < 2000:
        if sha(frozen) not in identity['inputs'].values():
            raise ValueError('Read subsets differ from the training run')
        subsets=original.read_ids(frozen,a.depth,set(core))
    work,reduced,selected_ids=original.depth_matrix(matrix,metadata,subsets,core,{r['biosample_accession'] for r in train},a.depth,a.train_rep)
    lookup={r['biosample_accession']:r for r in reduced};fit=[lookup[r['biosample_accession']] for r in train];testrows=[lookup[r['biosample_accession']] for r in test]
    pca,transformed=original.fit_pca_bags(work,fit,testrows,256,50000,original.stable_seed('anchor_outer_pca',a.fold))
    config=json.loads((src/'selected_candidate.json').read_text())
    candidate=original.Candidate(**{k:config[k] for k in original.Candidate.__dataclass_fields__})
    samples=rows(PANEL/'packed_panel/samples.tsv');ids=[r['biosample_accession'] for r in samples]
    with np.load(PANEL/'test_time_saturation/subset_indices.npz') as f:
        assert f['sample_ids'].astype(str).tolist()==ids
        inds=(f['indices'][[i for i,d in enumerate(f['depths']) if int(d)==a.depth],:,:a.depth].astype(np.int32) if a.depth<2000 else np.broadcast_to(np.arange(2000),(1,len(ids),2000)))
    pb=np.load(PANEL/'packed_panel/embeddings.npy',mmap_mode='r')
    projected=[pca.transform(np.asarray(pb[i])).astype(np.float32)[:,:candidate.pca_dim] for i in range(len(ids))]
    results=np.zeros((3,len(inds),len(ids),5),dtype=np.float32);ont_probs=[];models=[]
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
            x=np.vstack([original.stable_read_membership(projected[i][inds[rep,i]],model) for i in range(len(ids))])
            results[k,rep]=original.downstream_probabilities(transform,classifier,x)
        models.append((model,transform,classifier))
    ref={r['sample_id']:r for r in rows(src/'outer_predictions.tsv') if int(r['replicate'])==1}
    expected=np.array([[float(ref[r['biosample_accession']][f'prob_{c}']) for c in CLASSES] for r in test])
    error=float(np.abs(np.mean(ont_probs,axis=0)-expected).max())
    if error>1e-5:raise RuntimeError(f'GMM ONT parity failed: {error}')
    assert np.isfinite(results).all() and np.allclose(results.sum(-1),1,atol=1e-5)
    target=OUT/'ten_train_repeats/gmm_soft_assignment'/f'depth_{a.depth:04d}'/f'train_rep_{a.train_rep:02d}'/f'outer_fold_{a.fold:02d}';target.mkdir(parents=True,exist_ok=True)
    p=target/'probabilities.npz';np.savez_compressed(p,probabilities=results,sample_ids=np.array(ids))
    with (target/'fitted_model.pkl').open('wb') as f:pickle.dump((pca,candidate,models),f,pickle.HIGHEST_PROTOCOL)
    (target/'COMPLETE.json').write_text(json.dumps({'source':str(src),'source_selected_sha256':sha(src/'selected_candidate.json'),'training_replicate':a.train_rep,'parity_max_abs_error':error,'probabilities_sha256':sha(p),'model_sha256':sha(target/'fitted_model.pkl'),'script_sha256':sha(Path(__file__)),'python':sys.executable},indent=2)+'\n')
    print('[COMPLETE]',a.depth,a.train_rep,a.fold,'parity',error,flush=True)
if __name__=='__main__':main()

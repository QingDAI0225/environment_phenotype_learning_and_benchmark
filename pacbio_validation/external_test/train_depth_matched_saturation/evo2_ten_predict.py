#!/usr/bin/env python3
"""Run saved ten-training-repeat Evo2 ABMIL models using existing inference helpers."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
import predict as old
BASE=old.ANALYSES/'abmil_reconstructed_index_parity_v1'
SOURCE=old.ANALYSES/'environment_attention_optuna_expanded56_v2/embedding'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--depth',type=int,required=True);ap.add_argument('--fold',type=int,required=True);ap.add_argument('--train-rep',type=int,choices=range(1,11),required=True);a=ap.parse_args()
    src=BASE/'matched_10_train'/f'depth_{a.depth:04d}'/f'train_rep_{a.train_rep:02d}'/f'outer_fold_{a.fold:02d}'
    checkpoints,hashes=old.checked_checkpoints(src,a.depth,a.fold)
    sys.path[:0]=[str(old.SNAPSHOT/x) for x in ('embedding_depth_retrain','taxonomy','shared')]
    from dataset import asset_identities,file_map,load_bags,read_subsets
    refs=[]
    for seed in (1,2,3):
        p=src/f'seed_{seed}_predictions.tsv';m=json.loads((src/f'seed_{seed}_COMPLETE.json').read_text())
        assert old.digest(p)==m['predictions_sha256']
        refs.append({r['sample_id']:r for r in old.read_tsv(p) if int(r['replicate'])==1})
    ids=sorted(refs[0]);assert len(ids)==25
    original=json.loads((SOURCE/f'outer_fold_{a.fold:02d}/run_manifest.json').read_text())
    index={r['biosample_accession']:r for r in old.read_tsv(Path(original['embedding']['run_index']))}
    subset=read_subsets(BASE/'frozen_inputs/subsets_nine.tsv',a.depth,set(ids))
    paths=file_map(index,{s:subset[(1,s)] for s in ids})
    assets=asset_identities(Path(original['embedding']['asset_manifest']),{p for v in paths.values() for p in v.values()})
    raw=load_bags(paths,assets);device=torch.device('cpu')
    labels=np.array([old.EMBEDDING_ORDER.index(refs[0][s]['true_label']) for s in ids])
    errors=[]
    for k,ck in enumerate(checkpoints):
        model=old.embedding_model(ck['candidate'],int(ck['transform']['effective_dim']));model.load_state_dict(ck['state_dict']);model.eval()
        bags=[torch.from_numpy(old.apply_read_space(np.stack([raw[s][rid] for rid in sorted(raw[s])]),ck['transform'])) for s in ids]
        with torch.inference_mode():obs=np.asarray(old.evaluate_bags(model,bags,None,labels,8,device)['probs'])
        expected=np.array([[float(refs[k][s][f'prob_{c}']) for c in old.EMBEDDING_ORDER] for s in ids])
        error=float(np.abs(obs-expected).max());errors.append(error)
        if error>5e-5:raise RuntimeError(f'ONT parity failed: {errors}')
    samples=old.read_tsv(old.PANEL/'packed_panel/samples.tsv')
    indices=old.load_subsets(a.depth,samples)
    result=old.evo2_predictions(checkpoints,a.depth,samples,indices,device)
    assert np.isfinite(result).all() and np.allclose(result.sum(-1),1,atol=1e-5)
    target=old.OUT/'ten_train_repeats/evo2_abmil'/f'depth_{a.depth:04d}'/f'train_rep_{a.train_rep:02d}'/f'outer_fold_{a.fold:02d}';target.mkdir(parents=True,exist_ok=True)
    p=target/'probabilities.npz';np.savez_compressed(p,probabilities=result,sample_ids=np.array([r['biosample_accession'] for r in samples]))
    (target/'COMPLETE.json').write_text(json.dumps({'source':str(src),'source_model_sha256':hashes,'ont_parity_max_abs_error_by_seed':errors,'probabilities_sha256':old.digest(p),'training_replicate':a.train_rep,'depth':a.depth,'fold':a.fold,'script_sha256':old.digest(Path(__file__)),'inference_helper_sha256':old.digest(Path(old.__file__)),'python':sys.executable},indent=2)+'\n')
    print('[COMPLETE]',a.depth,a.train_rep,a.fold,'parity',errors,flush=True)
if __name__=='__main__':main()

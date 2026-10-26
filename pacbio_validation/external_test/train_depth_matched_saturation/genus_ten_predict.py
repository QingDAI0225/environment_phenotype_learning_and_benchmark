#!/usr/bin/env python3
"""Reuse original depth-specific genus ABMIL checkpoints and prediction code."""
import argparse,csv,gzip,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[5])))
OUT=Path(__file__).resolve().parent
PANEL=OUT.parent
BASE=ROOT/'embedding_results/method_benchmark_data_20260503/analyses/taxonomy_training_matched_fullpluspfp_v1'
CODE = Path(__file__).resolve().parents[3] / 'taxonomy'
sys.path[:0]=[str(CODE/'matched_depth_retrain'),str(CODE/'taxonomy_attention_mil')]
from taxonomy_abmil import bags,load_rank,class_prior
from run_nested_cv import predict,TaxonAttentionMIL
CLASSES=('Freshwater','Gut','Marine','Soil','Wastewater')
def rows(p):
    with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--depth',type=int,required=True);ap.add_argument('--fold',type=int,required=True);ap.add_argument('--train-rep',type=int,choices=range(1,11),required=True);a=ap.parse_args()
    samples=rows(PANEL/'packed_panel/samples.tsv');ids=[r['biosample_accession'] for r in samples]
    target=OUT/'ten_train_repeats/taxonomy_abmil_genus'/f'depth_{a.depth:04d}'/f'train_rep_{a.train_rep:02d}'/f'outer_fold_{a.fold:02d}';target.mkdir(parents=True,exist_ok=True)
    hashes=[];errors=[]
    if a.depth==2000:
        result=np.zeros((3,1,len(ids),5),dtype=np.float32)
        for seed in (1,2,3):
            src=PANEL/'taxonomy_abmil_genus/members'/f'member_fold{a.fold:02d}_seed{seed:02d}'
            marker=json.loads((src/'COMPLETE.json').read_text());p=src/'predictions.tsv'
            assert sha(p)==marker['predictions_sha256']
            lookup={r['biosample_accession']:r for r in rows(p)}
            result[seed-1,0]=[[float(lookup[s][f'prob_{c}']) for c in CLASSES] for s in ids]
            hashes.append(marker['source_model_sha256'])
        source=str(PANEL/'taxonomy_abmil_genus/members')
    else:
        src=BASE/'results/taxonomy_abmil/genus'/f'depth_{a.depth:04d}'/f'train_rep_{a.train_rep:02d}'/f'outer_fold_{a.fold:02d}'
        marker=json.loads((src/'COMPLETE.json').read_text());assert marker['identity']['rank']=='genus'
        splitpath=next(Path(p) for p in marker['identity']['inputs'] if p.endswith('core_project_nested_splits.tsv'))
        assert sha(splitpath)==marker['identity']['inputs'][str(splitpath)]
        split=[r for r in rows(splitpath) if int(r['outer_fold'])==a.fold]
        labels={r['biosample_accession']:CLASSES.index(r['environment']) for r in split}
        train=sorted({r['biosample_accession'] for r in split if r['split_role']=='inner_train'})
        assert len(train)==125
        refs=rows(src/'seed_predictions.tsv');assert sha(src/'seed_predictions.tsv')==marker['artifacts']['seed_predictions.tsv']
        test=sorted({r['sample_id'] for r in refs});assert len(test)==25
        ontcounts,_=load_rank(BASE/'reports_low9',a.depth,set(train),range(a.train_rep,a.train_rep+1),'genus')
        tc,_=load_rank(BASE/'reports_low9',a.depth,set(test),range(1,2),'genus');ontcounts.update(tc)
        prior=None if any(not ontcounts[(a.train_rep,s)] for s in train) else class_prior(train,labels)
        counts={}
        with gzip.open(PANEL/'test_time_saturation/taxonomy_counts.jsonl.gz','rt') as f:
            for line in f:
                r=json.loads(line)
                if r['depth']==a.depth:counts[(r['replicate'],r['biosample_accession'])]={k:int(v['count']) for k,v in r['counts']['G'].items()}
        assert len(counts)==10*len(ids)
        pblabels={r['biosample_accession']:CLASSES.index(r['environment']) for r in samples}
        result=np.zeros((3,10,len(ids),5),dtype=np.float32)
        for seed in (1,2,3):
            p=src/f'model_seed_{seed}.pt';assert sha(p)==marker['artifacts'][p.name];hashes.append(sha(p))
            ck=torch.load(p,map_location='cpu',weights_only=False);c=ck['candidate'];v=ck['vocabulary']
            n=ck['state_dict']['taxon_embedding.weight'].shape[0]
            model=TaxonAttentionMIL(n,int(c['embedding_dim']),int(c['attention_hidden_dim']),5,float(c['dropout']),str(c['attention_type']),str(c['classifier_head_type']),int(c['classifier_hidden_dim']))
            model.load_state_dict(ck['state_dict']);model.eval()
            obs,_=predict(model,bags(test,1,ontcounts,v,labels,empty_prior=prior),torch.device('cpu'))
            ref={r['sample_id']:r for r in refs if int(r['seed_index'])==seed and int(r['replicate'])==1}
            expected=np.array([[float(ref[s][f'prob_{cl}']) for cl in CLASSES] for s in test])
            error=float(np.abs(obs-expected).max());errors.append(error)
            if error>5e-5:raise RuntimeError(f'ONT genus parity failed: {error}')
            for rep in range(1,11):
                result[seed-1,rep-1],_=predict(model,bags(ids,rep,counts,v,pblabels,empty_prior=prior),torch.device('cpu'))
        source=str(src)
    assert np.isfinite(result).all() and np.allclose(result.sum(-1),1,atol=1e-5)
    p=target/'probabilities.npz';np.savez_compressed(p,probabilities=result,sample_ids=np.asarray(ids))
    (target/'COMPLETE.json').write_text(json.dumps({'source':source,'source_model_sha256':hashes,'ont_parity_max_abs_error_by_seed':errors,'probabilities_sha256':sha(p),'script_sha256':sha(Path(__file__)),'python':sys.executable,'training_replicate':a.train_rep,'rank':'genus','depth':a.depth,'fold':a.fold},indent=2)+'\n')
    print('[COMPLETE]',a.depth,a.fold,'parity',errors,flush=True)
if __name__=='__main__':main()

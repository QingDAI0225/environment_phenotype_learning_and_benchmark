#!/usr/bin/env python3
"""Run saved ten-training-repeat Evo2 ABMIL models using existing inference helpers."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
import evo2_inference as inference
BASE=inference.ANALYSES/'ont_evo2_depth'
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--depth", type=int, choices=inference.DEPTHS, required=True)
    ap.add_argument("--fold", type=int, choices=range(1, 7), required=True)
    ap.add_argument("--train-rep", type=int, choices=range(1, 11), required=True)
    ap.add_argument("--model-dir", type=Path, help="Directory containing the three ONT fold checkpoints")
    a = ap.parse_args()
    if a.depth == 2000 and a.train_rep != 1:
        ap.error("At full depth there is one training set per fold")
    if a.depth == 2000:
        root = inference.ANALYSES / "pacbio_matched_evo2" / "depth_2000"
    else:
        root = BASE / "matched_10_train" / f"depth_{a.depth:04d}" / f"train_rep_{a.train_rep:02d}"
    src = a.model_dir or root / f"outer_fold_{a.fold:02d}"
    checkpoints,hashes=inference.checked_checkpoints(src,a.depth,a.fold)
    device = torch.device('cpu')
    samples=inference.read_tsv(inference.PANEL/'packed_panel/samples.tsv')
    indices=inference.load_subsets(a.depth,samples)
    result=inference.evo2_predictions(checkpoints,a.depth,samples,indices,device)
    assert np.isfinite(result).all() and np.allclose(result.sum(-1),1,atol=1e-5)
    target=inference.OUT/'ten_train_repeats/evo2_abmil'/f'depth_{a.depth:04d}'/f'train_rep_{a.train_rep:02d}'/f'outer_fold_{a.fold:02d}';target.mkdir(parents=True,exist_ok=True)
    p=target/'probabilities.npz';np.savez_compressed(p,probabilities=result,sample_ids=np.array([r['biosample_accession'] for r in samples]))
    (target/'COMPLETE.json').write_text(json.dumps({'source':str(src),'source_model_sha256':hashes,'probabilities_sha256':inference.digest(p),'training_replicate':a.train_rep,'depth':a.depth,'fold':a.fold,'script_sha256':inference.digest(Path(__file__)),'inference_helper_sha256':inference.digest(Path(inference.__file__)),'python':sys.executable},indent=2)+'\n')
    print('[COMPLETE]',a.depth,a.train_rep,a.fold,flush=True)
if __name__=='__main__':main()

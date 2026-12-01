#!/usr/bin/env python3
"""Apply original BioProject-holdout genus ABMIL checkpoints at 2,000 reads."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__import__("os").environ.get("BENCHMARK_WORKSPACE", str(Path(__file__).resolve().parents[5])));OUT=ROOT / "pacbio_validation/external_test/train_depth_matched_saturation";PANEL=OUT.parent
BASE=ROOT/'embedding_results/method_benchmark_data_20260503/analyses'
SOURCE=BASE/'ont_taxonomy_full_depth'
CODE = Path(__file__).resolve().parents[3] / 'taxonomy'
sys.path[:0] = [str(CODE / 'taxonomy_attention_mil'), str(CODE / 'shared')]
from run_nested_cv import TaxonAttentionMIL,make_bags,predict
CLASSES=('Freshwater','Gut','Marine','Soil','Wastewater')
def rows(p):
 with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sample(s,label,path):
 counts={}
 with path.open() as f:
  for l in f:
   v=l.rstrip('\n').split('\t')
   if len(v)==6 and v[3]=='G' and int(v[1])>0:counts[v[4]]=(v[5].strip(),int(v[1]))
 return {'biosample_accession':s,'environment':label,'species':counts}
def predict_full_depth(fold):
 metadata=rows(PANEL/'packed_panel/samples.tsv');ids=[r['biosample_accession'] for r in metadata]
 pb=[sample(r['biosample_accession'],r['environment'],PANEL/'taxonomy/reports'/f"{r['biosample_accession']}.report.tsv") for r in metadata]
 result=np.empty((3,1,len(ids),5),dtype=np.float32);errors=[];hashes=[]
 for seed in (1,2,3):
  src=SOURCE/'abmil/genus'/f'outer_fold_{fold:02d}'/'final_refit'/f'seed_{seed}'
  m=json.loads((src/'COMPLETE.json').read_text())
  for name in ('model.pt','outer_predictions.tsv'):assert sha(src/name)==m['artifacts'][name]
  ck=torch.load(src/'model.pt',map_location='cpu',weights_only=False);c=ck['candidate'];v=ck['vocabulary']
  model=TaxonAttentionMIL(len(v),int(c['embedding_dim']),int(c['attention_hidden_dim']),5,float(c['dropout']),str(c['attention_type']),str(c['classifier_head_type']),int(c['classifier_hidden_dim']))
  model.load_state_dict(ck['state_dict']);model.eval()
  ref=rows(src/'outer_predictions.tsv')
  ont=[sample(r['sample_id'],r['true_label'],BASE/'taxonomy_training_matched_fullpluspfp_v1/reports_2000/reports'/f"{r['sample_id']}.k2000.r1.report.tsv") for r in ref]
  obs,_=predict(model,make_bags(ont,v),torch.device('cpu'))
  expected=np.array([[float(r[f'prob_{cl}']) for cl in CLASSES] for r in ref]);err=float(np.abs(obs-expected).max());errors.append(err)
  if err>5e-5:raise RuntimeError(f'Genus 2000 parity failed: {err}')
  result[seed-1,0],_=predict(model,make_bags(pb,v),torch.device('cpu'));hashes.append(m['artifacts']['model.pt'])
 target=OUT/'ten_train_repeats/taxonomy_abmil_genus/depth_2000/train_rep_01'/f'outer_fold_{fold:02d}';target.mkdir(parents=True,exist_ok=True)
 p=target/'probabilities.npz';np.savez_compressed(p,probabilities=result,sample_ids=np.array(ids))
 (target/'COMPLETE.json').write_text(json.dumps({'source':str(SOURCE/'abmil/genus'/f'outer_fold_{fold:02d}'),'source_model_sha256':hashes,'ont_parity_max_abs_error_by_seed':errors,'probabilities_sha256':sha(p),'script_sha256':sha(Path(__file__)),'python':sys.executable,'training_replicate':1,'training_samples_per_fold':125},indent=2)+'\n');print('[COMPLETE] genus2000',fold,errors)
if __name__ == "__main__":
 parser = argparse.ArgumentParser(description=__doc__)
 parser.add_argument("--fold", type=int, required=True, choices=range(1, 7))
 predict_full_depth(parser.parse_args().fold)

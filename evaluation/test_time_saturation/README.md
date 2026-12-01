# ONT prediction at reduced test depth

Models are trained on 2,000 fragments per BioSample. Each outer fold is tested at ten depths from 5 to 2,000 fragments. At each lower depth, all methods use the same ten read subsets. At 2,000 fragments, each sample is scored once.

Run `python reproduce.py ont-test-time` from the repository root to summarize predictions. The [ONT read subsets](../../shared/README.md) specify which reads each model scores.

- `run_taxonomy.py` evaluates family XGBoost, species elastic net and genus ABMIL using the full PlusPFP classifications. The selected XGBoost and elastic-net models are fitted on the 125 training samples in each fold.
- `evo2_abmil/seed_ensemble/run_saturation.py` applies the Evo2 ABMIL and mean-pooling checkpoints to the same read subsets.
- The Slurm scripts `anchor_subsets.slurm` and `anchor_units.slurm` under `scheduler/site_examples/` select the packed read embeddings and score the GMM models. `tnf_abmil.slurm` scores the TNF ABMIL models.

For example, evaluate the species elastic-net model on held-out BioSamples in fold 1 across all read depths. Run this after fitting the ONT taxonomy models and preparing the read subsets.

```bash
analyses="$BENCHMARK_WORKSPACE/embedding_results/method_benchmark_data_20260503/analyses"
python evaluation/test_time_saturation/run_taxonomy.py \
  --method elastic_net --fold 1 --out-root "$analyses/final_test_time_saturation_v1"
```

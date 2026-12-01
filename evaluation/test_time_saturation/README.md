# ONT prediction at reduced test depth

Models are trained on 2,000 fragments per BioSample. Each outer fold is tested at ten depths from 5 to 2,000 fragments. At each lower depth, all methods use the same ten read subsets. At 2,000 fragments, each sample is scored once.

Run `python reproduce.py ont-test-time` from the repository root to summarize predictions. The [ONT read subsets](../../shared/README.md) specify which reads each model scores.

- `run_taxonomy.py` evaluates family XGBoost, species elastic net and genus ABMIL using the full PlusPFP classifications. The selected XGBoost and elastic-net models are fitted on the 125 training samples in each fold.
- The [Evo2 seed-ensemble workflow](../../evo2_abmil/seed_ensemble/README.md) fits the ABMIL and mean-pooling models and scores both on the shared test subsets.
- The Slurm scripts `gmm_subsets.slurm` and `gmm_units.slurm` under `scheduler/site_examples/` select the packed read embeddings and score the GMM models. `tnf_abmil.slurm` scores the TNF ABMIL models.

For example, evaluate the species elastic-net model on held-out BioSamples in fold 1 across all read depths. Run this after fitting the ONT taxonomy models and preparing the read subsets.

```bash
analyses="$BENCHMARK_WORKSPACE/embedding_results/method_benchmark_data_20260503/analyses"
python evaluation/test_time_saturation/run_taxonomy.py \
  --method elastic_net --fold 1 --out-root "$analyses/ont_test_time_depth"
```

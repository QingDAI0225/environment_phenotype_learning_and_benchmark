# ONT prediction at reduced test depth

Models are trained on 2,000 fragments per BioSample. Each outer fold is tested at ten depths from 5 to 2,000 fragments. At each lower depth, all methods use the same ten read subsets. At 2,000 fragments, each sample is scored once.

Run `python reproduce.py ont-test-time` from the repository root to summarize predictions. The [read subsets and model inputs](../../BENCHMARK_INPUTS.json) identify the files used for each run.

- `run_taxonomy.py` evaluates family XGBoost, species elastic net and genus ABMIL using the full PlusPFP classifications. The selected XGBoost and elastic-net models are fitted on the 125 training samples in each fold.
- `evo2_abmil/seed_ensemble/run_saturation.py` applies the Evo2 ABMIL and mean-pooling checkpoints to the same read subsets.
- The Slurm scripts `anchor_subsets.slurm` and `anchor_units.slurm` under `scheduler/site_examples/` select the packed read embeddings and score the GMM models. `tnf_abmil.slurm` scores the TNF ABMIL models.

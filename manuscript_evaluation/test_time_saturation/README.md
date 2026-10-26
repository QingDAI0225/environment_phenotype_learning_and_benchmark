# Fixed-model test-time saturation

This directory evaluates the methods in the matched-retraining figure at
5, 10, 20, 50, 100, 300, 500, 1,000, 1,500, and 2,000 test fragments per
BioSample. Training remains at 2,000 fragments. Each lower depth has ten test
subsets, with identical read IDs across methods. The canonical subset file is
`analyses/abmil_reconstructed_index_parity_v1/frozen_inputs/subsets_nine.tsv`
(SHA256 `4d3400958de909a4044c270137d4524aa2d8c9d677a3bc6a8c61429d4b9022a5`).
The 2,000-fragment condition uses the full-depth test bag once.

`run_taxonomy.py` evaluates family XGBoost, species elastic net, and genus
ABMIL from the full PlusPFP training reports, selected candidates, and ABMIL
checkpoints. The selected XGBoost configuration is fitted once per fold on the
same 125 full-depth training BioSamples, saved as `fitted_model.joblib`, and
used for all ten test depths. These six saved estimators also define the
standalone main-table endpoint. Their hashes and software versions are in
`analyses/final_test_time_saturation_v1/RUN_MANIFEST.json`; copies of the
models and completion records are in `manuscript_outputs/model_results/`.
Elastic net is refit from its selected configuration and checked at full
depth. Low-depth taxonomy reports use the frozen full PlusPFP read
classifications.
The runner also supports the species ABMIL rank comparison; the manuscript
depth figure displays genus ABMIL.

`scheduler/site_examples/evo2_abmil.slurm` and `scheduler/site_examples/mean_pooling.slurm` use the shared
`evo2_abmil/seed_ensemble/run_saturation.py` inference code with their
respective stored checkpoint manifests. `scheduler/site_examples/anchor_subsets.slurm` builds read
indices for the accepted GMM packed embedding rows; `scheduler/site_examples/anchor_units.slurm`
applies the accepted GMM fold models. `scheduler/site_examples/tnf_abmil.slurm` loads the TNF models
used at the 2,000-fragment endpoint of the matched-retraining ablation.
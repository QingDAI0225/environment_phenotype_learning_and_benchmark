# Slurm examples

`site_examples/` contains submission scripts for data preparation, model fitting and evaluation. Set the asset paths, environment paths, account and partition for your cluster before submitting. Python entrypoints are documented in each analysis directory.

Submit from the repository root, or set `BENCHMARK_REPO` to the checkout directory. Set `PROJECT_ROOT` to the data workspace if it is separate.

For example, after preparing the nine ONT read subsets and Evo2 embeddings, submit the matched-depth training array from the repository root. Activate the Evo2 ABMIL Conda environment and export `RUN_INDEX` and `ASSET_MANIFEST` as in the [ONT embedding instructions](../embedding/README.md).

```bash
mkdir -p slurm_logs
sbatch --array=1-540 scheduler/site_examples/evo2_abmil/embedding_depth_retrain/run_matched_9depth.slurm
```

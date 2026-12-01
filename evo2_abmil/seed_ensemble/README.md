# Evo2 ABMIL seed ensembles

Input: full-depth Evo2 embeddings, fixed BioProject split, selected ABMIL configuration and ordered model seeds.

Output: seed-4–10 refits, held-out predictions for ensembles of one through ten seeds, and the ensemble-size curve.

Run: `prepare.py --embedding-run-root RUN_ROOT --out-dir OUT_DIR --subset-manifest SUBSETS` creates refit and saturation task manifests. Set `METHOD_BENCHMARK_EXPORT_ROOT` to this repository's `evo2_abmil/` directory, `TASK_MANIFEST` to the generated task file and `ENV_PATH` to the Evo2 ABMIL environment. Submit `scheduler/site_examples/evo2_abmil/seed_ensemble/refit_array.slurm`, then `scheduler/site_examples/evo2_abmil/seed_ensemble/saturation_array.slurm`, and run `aggregate.py` after all tasks finish. Use the nine-depth read-ID table from the [subset builder](../../shared/README.md) for SUBSETS.

For example, once the six full-depth folds are fitted, prepare the seed and read-depth task lists from the repository root.

```bash
analyses="$BENCHMARK_WORKSPACE/embedding_results/method_benchmark_data_20260503/analyses"
python evo2_abmil/seed_ensemble/prepare.py \
  --embedding-run-root "$analyses/environment_attention_optuna_expanded56_v2/embedding" \
  --subset-manifest "$analyses/ont_read_subsets/subsets_nine.tsv" \
  --out-dir "$analyses/ont_seed_ensemble"
```

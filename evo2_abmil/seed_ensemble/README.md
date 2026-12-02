# Evo2 ABMIL seed ensembles

Each ONT fold uses its selected full-depth configuration. The ten-seed ABMIL ensemble uses the three models from fold training and seven fits with seeds 4–10. The mean-pooling control in Fig. 1B uses three fits per fold.

From the repository root, submit one full-depth fit per ONT fold using `RUN_INDEX` and `ASSET_MANIFEST` from the [embedding workflow](../../embedding/README.md). The example uses your Slurm defaults. To select an account and partition, pass `-A your_account -p your_partition` to `submit.sh` or export `ACCOUNT` and `PARTITION`. Set `CONTROLLER_PARTITION` if the controller jobs run on a separate partition.

```bash
analyses="$BENCHMARK_WORKSPACE/embedding_results/method_benchmark_data_20260503/analyses"
for fold in $(seq 1 6); do
  MODALITY=embedding OUTER_FOLD="$fold" \
    OUT_DIR="$analyses/ont_full_depth/embedding/outer_fold_$(printf '%02d' "$fold")" \
    RUN_INDEX="$RUN_INDEX" SHARED_ASSET_MANIFEST="$ASSET_MANIFEST" \
    bash scheduler/site_examples/evo2_abmil/reference_source/environment_attention_optuna/submit.sh || exit 1
done
```

Once all six folds finish, prepare the ABMIL task lists using those folds and the [read subsets](../../shared/README.md).

```bash
python evo2_abmil/seed_ensemble/prepare.py \
  --embedding-run-root "$analyses/ont_full_depth/embedding" \
  --subset-manifest "$analyses/ont_read_subsets/subsets_nine.tsv" \
  --out-dir "$analyses/ont_seed_ensemble"
```

For mean pooling, prepare the tasks for the same folds and read subsets.

```bash
python evo2_abmil/seed_ensemble/prepare.py --mean-pooling \
  --embedding-run-root "$analyses/ont_full_depth/embedding" \
  --subset-manifest "$analyses/ont_read_subsets/subsets_nine.tsv" \
  --out-dir "$analyses/ont_mean_pooling"
```

Set `METHOD_BENCHMARK_EXPORT_ROOT="$PWD/evo2_abmil"` and `ENV_PATH` to the Evo2 ABMIL Conda environment directory. Use the task files from the output directory for the model you are running.

| Step | Task file for `TASK_MANIFEST` | Slurm array |
| --- | --- | --- |
| Fit models | `refit_tasks.tsv` | [refit_array.slurm](../../scheduler/site_examples/evo2_abmil/seed_ensemble/refit_array.slurm), tasks 1–42 for ABMIL or 1–18 for mean pooling |
| Score held-out read subsets with the fitted models | `saturation_tasks.tsv` | [saturation_array.slurm](../../scheduler/site_examples/evo2_abmil/seed_ensemble/saturation_array.slurm), tasks 1–6 |

Run `python evo2_abmil/seed_ensemble/aggregate.py --out-dir "$analyses/ont_seed_ensemble"` for the ten-seed ABMIL ensemble-size and read-depth curves. Once all Fig. 1B methods have produced fold predictions, run `python reproduce.py ont-test-time` from the repository root to score the [reduced-test-depth curves](../../evaluation/test_time_saturation/README.md), including three-seed mean pooling.

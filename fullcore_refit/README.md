# Full-core refits for PacBio prediction

For fixed-model PacBio prediction, fit each selected configuration on all 150 ONT core samples at 2,000 reads per sample. The [matched-depth experiment](../pacbio_validation/external_test/README.md) uses the ONT outer-fold models trained at each read depth.

Run from the repository root with `BENCHMARK_WORKSPACE` set to the data directory. Models are stored in `$BENCHMARK_WORKSPACE/fullcore_models`. Set `BENCHMARK_FULLCORE` to choose another model directory for training and prediction.

```bash
analyses="$BENCHMARK_WORKSPACE/embedding_results/method_benchmark_data_20260503/analyses"
panel="$BENCHMARK_WORKSPACE/pacbio_validation/external_test"
models="${BENCHMARK_FULLCORE:-$BENCHMARK_WORKSPACE/fullcore_models}"
```

## Genus ABMIL

Use the full ONT and PacBio Kraken2 reports. The model reads genus clade counts from the `G` rows. The 18 fits use the six selected fold configurations and three seeds per configuration.

```bash
python fullcore_refit/build_attention_members.py --method taxonomy_abmil_genus
for task in $(seq 1 18); do
  python fullcore_refit/attention_member.py --modality taxonomy --method-name taxonomy_abmil_genus \
    --task-manifest "$models/inputs/taxonomy_abmil_genus_members.tsv" --task-id "$task" \
    --core-metadata metadata/core_samples.tsv --core-reports "$analyses/ont_kraken2/reports" \
    --panel-metadata "$panel/fragment_manifest.tsv" --panel-reports "$panel/taxonomy/reports" \
    --out-root "$models" || exit 1
done
```

A PacBio sample with no genus in the training vocabulary receives a probability of 0.2 for each environment.

For species ABMIL, use `taxonomy_abmil_species` for both `--method` and `--method-name`, and pass `$models/inputs/taxonomy_abmil_species_members.tsv` as the task manifest.

## Family XGBoost and species elastic net

Run `python fullcore_refit/build_taxonomy_members.py --method xgb_family` for family XGBoost or use `--method enet_species` for species elastic net. Each command writes 18 tasks to `inputs/METHOD/METHOD_members.tsv` under the model directory.

For each task, run `fullcore_refit/run_fullcore_final_train.py` with its configuration file (`--selected-trial`), seed (`--seed`), rank (`--rank-level`), ONT count tables (`--summary-root`) and run index (`--run-index`). Use `--model-type xgboost` for XGBoost or `--model-type elastic_net --max-iter 20000` for elastic net. Set `--out-dir` to `$models/METHOD/members/member_MEMBER_ID/model`, using the task's `member_id`, such as `fold01_seed01`.

## Evo2 ABMIL and GMM soft assignment

For Evo2 ABMIL, fit the scaler and PCA on the packed ONT reads and project the PacBio reads. Prepare transforms with 512, 1,024, 1,536 and 2,048 components. Each fold uses its selected transform and ten model seeds.

```bash
for dim in 512 1024 1536 2048; do
  python fullcore_refit/build_embedding_pca_cache.py \
    --core-packed "$analyses/ont_gmm_full_depth/assets/packed" --panel-packed "$panel/packed_panel" \
    --pca-dim "$dim" --out-dir "$models/embedding_pca_cache" || exit 1
done
python fullcore_refit/build_attention_members.py --method evo2_abmil
for task in $(seq 1 60); do
  python fullcore_refit/attention_member.py --modality embedding --method-name evo2_abmil_10seed \
    --task-manifest "$models/inputs/evo2_abmil_10seed_members.tsv" --task-id "$task" \
    --core-metadata metadata/core_samples.tsv --panel-metadata "$panel/fragment_manifest.tsv" \
    --pca-cache "$models/embedding_pca_cache" --out-root "$models" || exit 1
done
```

The three-seed ensemble uses seeds 1–3 of each configuration.

For GMM soft assignment, run `python fullcore_refit/build_embedding_baseline_members.py --method gmm_soft_assignment` to collect the fold selections. Run `python fullcore_refit/build_gmm_pca.py FOLD` for folds 1–6, then `python fullcore_refit/gmm_member.py TASK` for tasks 1–18.

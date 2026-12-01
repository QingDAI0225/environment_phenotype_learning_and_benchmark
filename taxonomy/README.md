# Taxonomy models

Use `taxonomy/prepare_kraken2_benchmark_inputs.py` to build family, genus and species count tables from the PlusPFP Kraken2 reports. All three classifiers use the same [ONT splits](../metadata/core_project_nested_splits.tsv) and [read subsets](../shared/README.md).

The following Slurm scripts are in `scheduler/site_examples/taxonomy/matched_depth_retrain/`.

| Analysis | How to run it |
| --- | --- |
| Full-depth XGBoost | Use `fit_classical.slurm` with `METHOD=xgb` and `DEPTH_SET=2000` for family, and `fit_xgb64_genus_species_2000.slurm` for genus and species. |
| Elastic net | Use `fit_classical.slurm` with `METHOD=elastic_net`. |
| Taxonomy ABMIL | Use `fit_abmil.slurm` with `RANK=genus` or `RANK=species`. The depth figures show genus ABMIL. |

For depth-matched training, set `DEPTH_SET=low9`. The 540 tasks cover nine depths, ten training subsets and six folds. Use `aggregate_abmil_rank.slurm` to score the ABMIL predictions. The 2,000-read endpoint uses the full-depth predictions.

For the full-depth taxonomy ABMIL folds, use `fullcore_refit/convert_abmil_rank_reports.py --source-reports KRAKEN_REPORTS --panel-metadata metadata/core_samples.tsv --out-dir RANK_REPORTS` to select the counts at each rank. From the repository root, submit `scheduler/site_examples/evo2_abmil/reference_source/environment_attention_optuna/submit.sh` with `MODALITY=taxonomy`, `REPORTS_DIR=RANK_REPORTS/RANK`, `OUTER_FOLD=1` through `6` and a separate `OUT_DIR` per fold under `embedding_results/method_benchmark_data_20260503/analyses/ont_taxonomy_full_depth/abmil/RANK/outer_fold_XX` in the workspace. Use the same submission script with `MODALITY=embedding` for the ONT full-depth seed ensemble.

For example, fit species elastic net on outer fold 1 at five reads per sample. Run this after building the ONT depth reports. The fold predictions are written under the specified results directory.

```bash
reports="$BENCHMARK_WORKSPACE/embedding_results/method_benchmark_data_20260503/analyses/taxonomy_training_matched_fullpluspfp_v1"
python taxonomy/matched_depth_retrain/classical.py \
  --method elastic_net --rank species --depth 5 --outer-fold 1 --train-replicate 1 \
  --align-main --enet-max-iter 20000 --report-root "$reports/reports_low9" \
  --subset-manifest "$reports/reports_low9/sampled_read_id_manifest.tsv" --out-dir "$reports/results"
```

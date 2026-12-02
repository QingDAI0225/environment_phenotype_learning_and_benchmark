# Taxonomy models

The full-depth models use family, genus and species counts from the ONT PlusPFP Kraken2 reports. All three classifiers use the same [ONT splits](../metadata/core_project_nested_splits.tsv) and [read subsets](../shared/README.md).

The following Slurm scripts are in `scheduler/site_examples/taxonomy/matched_depth_retrain/`.

| Analysis | How to run it |
| --- | --- |
| Full-depth XGBoost | Use `fit_classical.slurm` with `METHOD=xgb` and `DEPTH_SET=2000` for family, and `fit_xgb64_genus_species_2000.slurm` for genus and species. |
| Elastic net | Use `fit_classical.slurm` with `METHOD=elastic_net`. |
| Taxonomy ABMIL | Use `fit_abmil.slurm` with `RANK=genus` or `RANK=species`. The depth figures show genus ABMIL. |

After fitting XGBoost, `python reproduce.py core` pools the six held-out folds for genus and species. Table 1 uses the saved full-depth family XGBoost models. To export predictions and scores from the 2,000-read depth-matched fits at all three ranks, run this command from the repository root.

```bash
xgb="$BENCHMARK_WORKSPACE/embedding_results/method_benchmark_data_20260503/analyses/ont_taxonomy_matched_depth"
python taxonomy/aggregate_xgb64_main.py --result-root "$xgb/results" --out-dir "$xgb/performance"
```

For `fit_classical.slurm` and `fit_abmil.slurm`, submit `--array=1-540` with `DEPTH_SET=low9` to cover nine depths, ten training subsets and six folds. With `DEPTH_SET=2000`, submit `--array=1-6` to run one task per fold using all 2,000 reads per sample. Use `aggregate_abmil_rank.slurm` to score the ABMIL predictions. The 2,000-read endpoint uses the full-depth predictions.

For the full-depth taxonomy ABMIL folds, use `fullcore_refit/convert_abmil_rank_reports.py --source-reports KRAKEN_REPORTS --panel-metadata metadata/core_samples.tsv --out-dir RANK_REPORTS` to select the counts at each rank. From the repository root, run `bash scheduler/site_examples/evo2_abmil/reference_source/environment_attention_optuna/submit.sh` with `MODALITY=taxonomy`, `REPORTS_DIR=RANK_REPORTS/RANK`, `OUTER_FOLD=1` through `6` and a separate `OUT_DIR` per fold under `embedding_results/method_benchmark_data_20260503/analyses/ont_taxonomy_full_depth/abmil/RANK/outer_fold_XX` in the workspace. The [full-depth Evo2 example](../evo2_abmil/seed_ensemble/README.md) shows how to set the Slurm account and partition for this script.

Fit the full-depth elastic-net models from the repository root in the taxonomy ML environment. Each fold fits all three ranks.

```bash
analyses="$BENCHMARK_WORKSPACE/embedding_results/method_benchmark_data_20260503/analyses"
tax="$analyses/ont_taxonomy_full_depth"
KRAKEN2_ANALYSIS_ROOT="$tax" python taxonomy/taxonomy/summarize_kraken2_reports.py --reports "$analyses/ont_kraken2/reports"
for fold in $(seq 1 6); do
  PYTHONPATH="$PWD/taxonomy/shared" python taxonomy/taxonomy/run_elastic_net_nested_cv.py \
    --run-index metadata/core_run_index_subset.tsv --kraken-summary-root "$tax/summaries" \
    --out-dir "$tax/elastic_net" --outer-fold "$fold" --seed 1729 --max-iter 20000 || exit 1
done
```

The [ONT evaluation](../evaluation/README.md) pools the full-depth elastic-net and taxonomy ABMIL predictions for Table 1. Use `python reproduce.py taxonomy-oof` to export just those prediction tables.

For example, fit species elastic net on outer fold 1 at five reads per sample. Run this after building the ONT depth reports. The fold predictions are written under the specified results directory.

```bash
reports="$BENCHMARK_WORKSPACE/embedding_results/method_benchmark_data_20260503/analyses/ont_taxonomy_matched_depth"
python taxonomy/matched_depth_retrain/classical.py \
  --method elastic_net --rank species --depth 5 --outer-fold 1 --train-replicate 1 \
  --align-main --enet-max-iter 20000 --report-root "$reports/reports_low9" \
  --subset-manifest "$reports/reports_low9/sampled_read_id_manifest.tsv" --out-dir "$reports/results"
```

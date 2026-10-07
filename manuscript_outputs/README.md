# Benchmark results

This directory contains the benchmark tables, figures, and prediction records. `RESULT_FILES.tsv` records each file's source path, SHA256, and size. Method code is in the corresponding workflow directories. The six family XGBoost estimators used for test-time saturation are in `model_results/`; input asset paths and hashes are in the root `BENCHMARK_INPUTS.json`.

| Folder | Contents | Use |
| --- | --- | --- |
| `tables/` | Current 18-row main table, external panel overall and BioProject-level results, within-taxon group composition and input provenance | Report the main-table numbers |
| `figures/` | Current main F1, matched retraining, fixed-model test-time saturation, six-fold confusion, Kraken classification, Evo2 seed-count and within-taxon figures/data | Update figure assets and legends |
| `model_results/` | Frozen 2,000-fragment OOF predictions, taxonomy/fusion summaries and strategy selections | Recalculate table metrics; inspect model comparisons |
| `matched_retraining/` | Nine depth series, per-fit scores and completion records, including genus and species taxonomy ABMIL | Update depth comparison and ablation text |
| `within_taxon/` | Observed 11-point probe audit and final 5,000 joint BioProject permutation results | Update within-taxon control text |
| `challenging_panel/` | 50-sample external panel metrics, probabilities and provenance, indexed after `RESULTS_COMPLETE.json` validation | Update external performance and paired project comparison |

`model_results/evo2_abmil_10seed_oof_predictions.tsv` gives the ten-seed mean probability for each of the 150 BioSamples. `tables/core_main_table_current.provenance.json` records the hashes of the per-seed predictions used to calculate it.

Refresh the current outputs after rerunning `manuscript_evaluation/build_manuscript_results.py` and `plot_core_oof_confusion.py`:

```bash
conda_envs/method_benchmark_ml_20260819_recovered/bin/python \
  git_export/metagenomic_environment_benchmark_release/manuscript_evaluation/collect_manuscript_outputs.py
```

Run from the project root with the input paths in `BENCHMARK_INPUTS.json`. The collector verifies source hashes before copying results.

The Kraken classified-fraction plot uses full PlusPFP direct/taxon read counts for nested family, genus and species coverage. Its input TSV and report audit are included beside the PDF, PNG and SVG.

The collector includes the completed external ONT panel under `challenging_panel/` after validating its `RESULTS_COMPLETE.json` audit.

Within-taxon macro F1 is presented as two paired A/B figures, one for Evo2 and one for TNF. Panel A shows per-taxon lollipops with that representation's own permutation mean in gray; panel B shows its 5,000-permutation global null distribution. Each figure has matching PDF, PNG, SVG, TSV and audit JSON files.

The matched retraining figure shows taxonomy family XGBoost, species elastic net, genus ABMIL, Evo2 ABMIL with three and ten seeds, anchor allocation, and the two Evo2 ablations on one axis. The Evo2 curves share the same depth grid and 2,000-read endpoints reported in the main table. Species ABMIL is retained in the full rank table.

`figures/test_time_fragment_depth_saturation_current.{tsv,pdf,png}` uses the same frozen read IDs across methods and displays genus taxonomy ABMIL. The six family XGBoost estimators are included under `model_results/taxonomy_xgb_family_saved/`; their hashes and run settings are in `model_results/test_time_saturation_RUN_MANIFEST.json`. XGBoost fusion uses a separate genus taxonomy branch, whose selected policies are recorded in `model_results/fusion_selected_strategies.tsv`. `model_results/taxonomy_abmil_genus_provenance.json` records the genus inputs, scripts, model completion records, outputs and job IDs.

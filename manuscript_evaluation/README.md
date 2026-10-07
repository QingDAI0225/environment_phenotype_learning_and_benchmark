# Manuscript tables and figures

**Input:** specified six-fold out-of-fold predictions for all 2,000-fragment methods, fusion aggregates, matched-depth aggregates and the canonical 150-BioSample labels. The scripts verify sample/fold identities and score parity before plotting.

**Output:** `manuscript/tables/core_main_table_current.tsv` and `.tex`, its provenance JSON, main macro-F1 plot, matched-retraining and fixed-model test-time saturation plots and TSVs, `manuscript/figures/core_oof_confusion_matrices_current.*`, one 29-group accuracy A/B/C figure and paired macro-F1 A/B figures for Evo2 and TNF. Confusion matrices show pooled six-fold held-out counts, with 30 BioSamples in each true-class row; the LDA matrix averages nine protocol models.

`refresh_release.slurm` runs the reporting scripts, collects the publication files and verifies the packaged checksums after all model jobs finish. Its logs are written under the project `slurm_logs/` directory.

**Run:** from the project root, after restoring all method result paths:

```bash
conda_envs/method_benchmark_ml_20260819_recovered/bin/python git_export/metagenomic_environment_benchmark_release/manuscript_evaluation/build_manuscript_results.py
conda_envs/method_benchmark_ml_20260819_recovered/bin/python git_export/metagenomic_environment_benchmark_release/manuscript_evaluation/plot_core_oof_confusion.py
```

The first command builds the main table and saturation figure; the second builds confusion matrices from the same held-out predictions. Run `plot_kraken_classified_fraction.py` to render nested family/genus/species coverage from the full PlusPFP report summary. Run `plot_within_taxon_metric_comparison.py` to render the final accuracy and macro-F1 figures against the frozen 5,000-map joint BioProject permutation null. The scripts write under `manuscript/`, outside this code package.

`test_time_saturation/` contains fixed-model inference for the matched-retraining methods, including genus and species taxonomy ABMIL, on the same frozen test read IDs. Its README gives the Slurm order, accepted model inputs, endpoint checks, and figure output path.

The family XGBoost row uses the six saved estimators in `analyses/final_test_time_saturation_v1/xgb/`. XGBoost fusion uses genus taxonomy XGBoost and its accepted genus outer-fold probabilities as its taxonomy fallback. The saved family-model pooled macro F1 is 0.9057010785824346.

`collect_manuscript_outputs.py` copies the verified table, figures, OOF files, matched series, saved family XGBoost models and taxon-control results into `../manuscript_outputs/` and writes `RESULT_FILES.tsv`. Run it after the reporting scripts and `test_time_saturation/aggregate.py`.

The matched-depth plot places the five main methods, two ablations and the ten-seed Evo2 ABMIL sensitivity series on one axis. Both three- and ten-seed Evo2 series cover the nine lower depths and use their respective 2,000-read main-table results as endpoints.

`build_within_taxon_null_table.py` audits all 5,000 per-permutation taxon scores and produces a supplementary observed-versus-null balanced-accuracy table plus a per-taxon data table. It adds the TNF row when the matched TNF `FINAL_AUDIT.json` is complete; the output collector includes this table only after both representations are present.

`plot_within_taxon_metric_comparison.py` renders the accuracy A/B/C figure and paired macro-F1 A/B figures for Evo2 and TNF from the same 29 taxon groups. Family and genus ancestors precede exact genus and species taxids. Accuracy panel A shows separate gray per-taxon permutation means for Evo2 and TNF; the frozen BA nulls provide these values because held-out read counts are balanced across environments. The macro-F1 figures use `within_taxon/permutation/macro_f1_null.py`, which refits outer folds using the frozen per-fold C selections on the original 5,000 shared BioProject maps and verifies that each reconstructed BA matches the stored result. In each macro-F1 A/B figure, panel A shows that representation's own per-taxon permutation mean and panel B shows its global null distribution. Outputs are written to `manuscript/figures/within_taxon_accuracy_abc_current.*` and `manuscript/figures/within_taxon_{evo2,tnf}_macro_f1_ab_current.*`.

# Manuscript reporting

`build_manuscript_results.py` scores original frozen OOF probabilities and checks all 14 retained full-depth rows against accepted values. It also validates nine matched-depth method series (including rank sensitivity). Main plots display genus taxonomy ABMIL. `export_overleaf_core_table.py` selects the eight manuscript rows. K-means LDA scores average nine separately scored models.

`summarize_core_oof_confusion.py` tabulates pooled held-out counts in `manuscript_outputs/tables/core_oof_confusion_matrices_current.tsv`. `test_time_saturation/aggregate.py` scores the ONT fixed-model test-time series. Outputs are confined to this repository's `manuscript_outputs/`.

From the repository root, run `python manuscript_evaluation/plot_core_oof_confusion.py --output-prefix ../core_oof_confusion/core_oof_confusion_matrices_current` to render the PDF and PNG from the packaged TSV.

Use `reproduce.py core` followed by `reproduce.py ont-test-time`. Raw prediction assets are located through `BENCHMARK_WORKSPACE`. Existing frozen outputs can be inspected without those assets. Within-taxon plotting scripts reuse the frozen probe and joint-null results.

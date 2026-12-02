# Figures

From the repository root, draw Figs. 1–4 as PNG, PDF and SVG files.

```bash
python reproduce.py figures --output-dir ../paper_figures
```

To draw Fig. 4 from PacBio scores calculated with `python reproduce.py pacbio --output-root ../pacbio_scores`, add `--pacbio-scores ../pacbio_scores`. For Fig. 2, set `WITHIN_TAXON_REPORT` to the directory written by the [within-taxon analysis](../within_taxon/README.md).

For Fig. 3, set `READ_LENGTH_WORK` to the segment-length work directory containing `evaluation/` to plot your own results. Without it, both `figures` and `read-length-figure` use the published results.

For the supplementary figures, run

```bash
python figures/plot_core_oof_confusion.py --output-prefix ../paper_figures/core_oof_confusion
python figures/plot_classification_coverage.py
```

To calculate the Fig. S2 coverage estimates from the ONT Kraken2 reports and plot them, run

```bash
python reproduce.py rank-coverage --output "$BENCHMARK_WORKSPACE/rank_coverage.tsv"
python figures/plot_classification_coverage.py --table "$BENCHMARK_WORKSPACE/rank_coverage.tsv"
```

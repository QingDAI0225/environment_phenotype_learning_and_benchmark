# PacBio evaluation

Run `python reproduce.py pacbio` to calculate scores for both PacBio experiments from the published predictions. In the depth-matched experiment, the 95% intervals use BioProject cluster bootstrap resampling.

To score the reduced-test-depth experiment, run the following command from the repository root. The scores are written to `../pacbio_scores/test_time/`.

```bash
python reproduce.py pacbio --analysis test_time --output-root ../pacbio_scores
```

To score a prediction file from your own run, pass `--predictions FILE` with `--analysis matched_depth` or `--analysis test_time`. Supply one row per evaluated BioSample at each depth and repeat for each method. Rows can appear in any order in a TSV or gzipped TSV. Predictions for excluded BioSamples are optional.

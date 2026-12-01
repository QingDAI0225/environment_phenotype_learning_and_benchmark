# PacBio evaluation

Run `python reproduce.py pacbio` to score the packaged predictions. To score new predictions, use `--analysis matched_depth` or `--analysis test_time` with `--predictions FILE --output-root DIR`. The input can be a TSV or a gzipped TSV. The scorer checks sample identities, environment labels and repeat coverage, then calculates the metrics and the matched-depth BioProject bootstrap intervals from those predictions.

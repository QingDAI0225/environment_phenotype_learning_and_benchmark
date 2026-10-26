# Reproduce PacBio results

From the repository root:

```bash
python pacbio_validation/scripts/external_benchmark/run.py
```

`config.json` specifies the evaluation manifest and compressed class-probability tables. The script checks sample labels, probability normalization and repeat coverage, recalculates metrics, and writes tables and A/B figures to `external_test/reports/`.

Use `--analysis matched_depth` or `--analysis test_time` to run one analysis, and `--output-root PATH` to choose the report directory.

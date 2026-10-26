# PacBio external benchmark

The evaluation includes 133 BioSamples: 48 canonical and 85 challenging. Panel membership is defined in `external_test/metadata/evaluation_groups.tsv`.

```bash
python reproduce.py pacbio
```

Run from the repository root to reproduce the matched-depth and fixed-model test-time saturation figures. Reports are written to `external_test/reports/`.

Matched-depth evaluation uses five methods and ten ONT training repeats by ten PacBio test subsets at each depth below 2,000 fragments. Fixed-model evaluation varies test depth using full-core ONT models. See [`external_test/README.md`](external_test/README.md) for panel counts, inputs and model protocols.

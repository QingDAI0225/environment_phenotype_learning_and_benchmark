# PacBio external benchmark

The evaluation includes 133 BioSamples in two groups, 48 Typical and 85 Challenging. Panel membership is defined in `external_test/metadata/evaluation_groups.tsv`.

```bash
python reproduce.py pacbio
python reproduce.py depth-figures
```

Run from the repository root. The first command regenerates the evaluation reports in `external_test/reports/`. The second renders the [combined PacBio depth figure](../manuscript_outputs/figures/pacbio_depth_saturation_ABCD.pdf) from the packaged summary tables.

Matched-depth evaluation uses five methods and ten ONT training repeats by ten PacBio test subsets at each depth below 2,000 fragments. Fixed-model evaluation varies test depth using full-core ONT models. See [`external_test/README.md`](external_test/README.md) for panel counts, inputs and model protocols.

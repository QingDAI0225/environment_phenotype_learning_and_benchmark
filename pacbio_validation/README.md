# PacBio external benchmark

The PacBio benchmark evaluates 48 Typical and 85 Challenging BioSamples. The [evaluation manifest](external_test/metadata/evaluation_groups.tsv) lists the environment and group for each BioSample.

From the repository root, score the published sample predictions and draw the depth curves.

```bash
python reproduce.py pacbio --output-root ../pacbio_scores
python reproduce.py depth-figures --pacbio-scores ../pacbio_scores
```

Matched-depth evaluation uses five methods and ten ONT training repeats by ten PacBio test subsets at each depth below 2,000 fragments. Fixed-model evaluation varies test depth using full-core ONT models. See the [PacBio workflow](external_test/README.md) to start from reads.

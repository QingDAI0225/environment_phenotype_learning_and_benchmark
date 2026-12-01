# PacBio external benchmark

The evaluation includes 133 BioSamples in two groups, 48 Typical and 85 Challenging. Each sample contributes 2,000 sampled 4-kb fragments.

## Reproduce the saturation figures

From the repository root, using the attention/reporting environment:

```bash
python pacbio_validation/scripts/external_benchmark/run.py
python reproduce.py depth-figures
```

The first command recalculates metrics from saved class probabilities, checks them against the reference results and writes per-protocol reports under `reports/`. The second renders the [combined PacBio depth figure](../../manuscript_outputs/figures/pacbio_depth_saturation_ABCD.pdf) from the packaged summary tables.

- [Evaluation manifest](metadata/evaluation_groups.tsv)
- [Sample accessions](metadata/samples_publication.tsv)
- [Matched-depth results](results/matched_depth/)
- [Fixed-model test-time results](results/test_time/)

## Evaluation panel

| Environment | Typical samples / projects | Challenging samples / projects |
| --- | ---: | ---: |
| Gut | 21 / 12 | 20 / 16 |
| Marine | 19 / 17 | 21 / 5 |
| Soil | 5 / 3 | 20 / 19 |
| Wastewater | 3 / 1 | 19 / 14 |
| Freshwater | 0 / 0 | 5 / 1 |

Projects represented in multiple environments contribute to more than one row. In the evaluation manifest, `evaluation_panel` uses the key `canonical` for Typical and `challenging` for Challenging. Macro-F1 averages four observed classes for Typical and five for Challenging. Both retain five-class model predictions.

## Evaluation protocol

Matched-depth evaluation applies ONT models trained at the corresponding PacBio fragment budget. Fixed-model evaluation uses models refitted on all 150 ONT core samples at 2,000 fragments and varies only the PacBio test input. Model fitting and preprocessing use ONT data.

The combined figure shows matched-depth testing in A and B and reduced test depth in C and D. Typical is on the left and Challenging is on the right. BioProject bootstrap intervals and paired-method comparisons are in `results/matched_depth/`.

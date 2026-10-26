# PacBio external benchmark

The evaluation includes 133 BioSamples: 48 canonical and 85 challenging. Each sample contributes 2,000 sampled 4-kb fragments.

## Reproduce the saturation figures

From the repository root, using the attention/reporting environment:

```bash
python pacbio_validation/scripts/external_benchmark/run.py
```

The command recalculates metrics from saved class probabilities, checks them against the reference results and writes both A/B figures under `reports/`.

- [Evaluation manifest](metadata/evaluation_groups.tsv)
- [Sample accessions](metadata/samples_publication.tsv)
- [Matched-depth results](results/matched_depth/)
- [Fixed-model test-time results](results/test_time/)

## Evaluation panel

| Environment | Canonical samples / projects | Challenging samples / projects |
| --- | ---: | ---: |
| Gut | 21 / 12 | 20 / 16 |
| Marine | 19 / 17 | 21 / 5 |
| Soil | 5 / 3 | 20 / 19 |
| Wastewater | 3 / 1 | 19 / 14 |
| Freshwater | 0 / 0 | 5 / 1 |

Projects represented in multiple environments contribute to more than one row. Use `evaluation_panel` in the evaluation manifest to select each panel. Canonical macro-F1 averages its four observed classes; challenging macro-F1 averages all five classes. Both retain five-class model predictions.

## Evaluation protocol

Matched-depth evaluation applies ONT models trained at the corresponding PacBio fragment budget. Fixed-model evaluation uses models refitted on all 150 ONT core samples at 2,000 fragments and varies only the PacBio test input. Model fitting and preprocessing use ONT data.

Figures show canonical as A and challenging as B. BioProject bootstrap intervals and paired-method comparisons are in `results/matched_depth/`.

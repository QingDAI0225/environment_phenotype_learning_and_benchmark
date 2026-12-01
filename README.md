# Metagenomic environment benchmark

Code and results for environmental-origin prediction from metagenomic reads.

This repository accompanies the [bioRxiv preprint](https://www.biorxiv.org/content/10.64898/2026.11.30.770276v1).

## Analyses

- Taxonomy and Evo2 classifiers on 150 ONT BioSamples under BioProject holdout.
- Matched-training and fixed-model test-time read-depth saturation on ONT and PacBio.
- Within-taxon Evo2/TNF probes and joint project-label permutations.
- ONT sequence-length ablation at 250 bp, 1 kb, 2 kb and 4 kb.

The PacBio evaluation includes **133 BioSamples** in two groups, **48 Typical** and **85 Challenging**.

## Reproduce tables and figures

Create the method-specific environments from `locks/`, then run:

```bash
python reproduce.py pacbio
python reproduce.py depth-figures
python reproduce.py read-length-figure
python reproduce.py verify
```

PacBio reports are written to `pacbio_validation/external_test/reports/`. Read-length figures use the evaluation tables in `read_length_ablation/results/`.

The combined [ONT depth figure](manuscript_outputs/figures/ont_depth_saturation_AB.pdf) and [PacBio depth figure](manuscript_outputs/figures/pacbio_depth_saturation_ABCD.pdf) use the packaged summary tables.

Recomputing the core table and ONT depth summaries requires the prediction assets listed in `BENCHMARK_INPUTS.json`:

```bash
export BENCHMARK_WORKSPACE=/path/to/benchmark-workspace
export PROJECT_ROOT="$BENCHMARK_WORKSPACE"
python reproduce.py core
python reproduce.py ont-test-time
```

## Model workflows

| Analysis | Code |
| --- | --- |
| Taxonomy XGBoost, elastic net and ABMIL | `taxonomy/` |
| Evo2 ABMIL and mean-pooling/TNF controls | `evo2_abmil/` |
| GMM soft assignment | `gmm_anchor/` |
| K-means XGBoost and LDA | `kmeans_xgb/`, `kmeans_lda/` |
| PacBio matched-depth evaluation | `pacbio_validation/external_test/train_depth_matched_saturation/` |
| PacBio fixed-model test-time evaluation | `fullcore_refit/`, `pacbio_validation/external_test/test_time_saturation/` |
| Within-taxon probes and permutations | `within_taxon/` |
| Sequence-length ablation | `read_length_ablation/` |

Training requires the fragment FASTAs, embeddings, Kraken database and model assets identified in `BENCHMARK_INPUTS.json` and `EXTERNAL_ASSETS.tsv`. These large assets are stored separately. Set `BENCHMARK_WORKSPACE` to the asset root and `PROJECT_ROOT` to the same directory. Within-taxon discovery, fitting and figure reproduction are documented in `within_taxon/README.md`. To redraw its packaged results, run `python reproduce.py within-taxon`.

## Reference files

- `MANUSCRIPT_CODE_MAP.tsv`: article sections, code entrypoints and result files.
- `metadata/core_samples_publication.tsv`: ONT sample accessions with `Group 1`–`Group 6` labels.
- `metadata/core_groups.tsv`: ONT group-to-BioProject mapping.
- `metadata/core_project_nested_splits.tsv`: model training and evaluation splits.
- `pacbio_validation/external_test/metadata/samples_publication.tsv`: PacBio sample accessions and final panel labels.
- `locks/`: Conda environment definitions.
- `CODE_SHA256.tsv` and `RESULT_SHA256.tsv`: code and result checksums.
- `VALIDATION.json`: completed reproduction checks.

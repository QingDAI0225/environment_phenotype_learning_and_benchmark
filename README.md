# Read-level sequence representations retain sample information in sparse metagenomes

This repository contains the code and results for [Read-level sequence representations retain sample information in sparse metagenomes](https://www.biorxiv.org/content/10.64898/2026.11.30.770276v1).

1. Predicting environment from [ONT metagenomes](metadata/README.md), comparing taxonomy-based and read-level methods across sequencing depths.
2. Testing ONT-trained models on PacBio metagenomes (133 BioSamples from 85 BioProjects).
3. Testing whether reads assigned to the same taxon still carry information about their source environment.
4. Testing how cutting 4-kb reads into shorter segments changes performance.

The [results](results/) and [plotting scripts](figures/) are included. Run `python reproduce.py figures` to redraw the four main figures in `paper_figures/` next to the repository.

## Run the benchmark

Run the commands from the repository root. Choose a workspace with room for the reads, embeddings and trained models.

```bash
export BENCHMARK_REPO="$PWD"
export BENCHMARK_WORKSPACE=/path/to/benchmark-data
export PROJECT_ROOT="$BENCHMARK_WORKSPACE"
```

The [environment files](locks/README.md) list the packages for each method.

1. [Prepare the ONT fragments](raw_read_preparation/README.md). Run `python reproduce.py ont-subsets` to write the read IDs for the depth experiments.
2. [Classify the reads with Kraken2](read_attention_taxonomy/README.md) and [compute the Evo2 embeddings](embedding/README.md).
3. Fit the [taxonomy models](taxonomy/README.md), [Evo2 ABMIL](evo2_abmil/README.md) and [GMM soft assignment](gmm_anchor/README.md) on the six ONT BioProject folds. The [evaluation instructions](evaluation/README.md) describe how to score the held-out samples.
4. [Prepare the PacBio panel and test the ONT models](pacbio_validation/external_test/README.md). The [within-taxon experiment](within_taxon/README.md) and [segment-length experiment](read_length_ablation/README.md) use the ONT reads and can run independently.

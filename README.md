# Read-level sequence representations retain sample information in sparse metagenomes

This repository contains the code and results for [Read-level sequence representations retain sample information in sparse metagenomes](https://www.biorxiv.org/content/10.64898/2026.11.30.770276v1).

## Benchmark workflow

We train models to predict the source environment of a metagenome from Oxford Nanopore (ONT) reads. We evaluate them on held-out ONT BioProjects and on an independent PacBio dataset. Two further analyses use the ONT reads to test what the sequence reveals within a taxon and how much fragment length matters.

```mermaid
flowchart TD
    ont["ONT core: 2,000 4-kb fragments per BioSample"]
    ont --> evo["Evo2 embeddings"]
    ont --> tnf["4-mer frequencies (TNF)"]
    ont --> kraken["Kraken2 read assignments<br/>and counts by family, genus or species"]
    evo --> fit["Fit separate sample-level models<br/>in six ONT BioProject folds"]
    tnf --> fit
    kraken --> fit
    fit --> ontTest["Held-out ONT depth curves (Fig. 1)"]
    fit -->|Depth-matched models or full-core refits| pbTest["PacBio depth curves (Fig. 4)"]
    pb["PacBio 4-kb fragments"] -->|Evo2 embeddings or taxon counts| pbTest
    evo --> within["Predict environment within each taxon<br/>using Evo2 or TNF (Fig. 2)"]
    tnf --> within
    kraken -.->|Group reads by exact taxid| within
    ont --> length["Split each fragment into segments<br/>and compare Evo2 with TNF by length (Fig. 3)"]
```

| Analysis | How the data are used | Run instructions |
| --- | --- | --- |
| ONT benchmark and read depth (Fig. 1) | Each outer fold trains on 125 BioSamples and tests on 25 from held-out BioProjects. In the depth-matched experiment, training and test samples contribute the same number of reads. In the reduced-test-depth experiment, training stays at 2,000 reads per sample. | [ONT model evaluation](evaluation/README.md) and [reduced test depth](evaluation/test_time_saturation/README.md) |
| PacBio transfer (Fig. 4) | The same ONT training design supplies the fold models for depth-matched testing. For reduced test depth, we refit on all 150 ONT samples at 2,000 reads per sample. Both experiments score Typical and Challenging samples separately (133 BioSamples from 85 BioProjects). | [PacBio preparation and prediction](pacbio_validation/external_test/README.md) and [full-core ONT refits](fullcore_refit/README.md) |
| Within-taxon prediction (Fig. 2) | For each of nine exact Kraken2 taxids, predict the environment of individual ONT fragments using Evo2 or tetranucleotide frequencies (TNF). Compare held-out performance with the distribution from permuting environment labels across BioProjects. | [Within-taxon analysis](within_taxon/README.md) |
| Segment length (Fig. 3) | Split the same ONT parent fragments into 250-bp, 1-kb, 2-kb or 4-kb segments. Compare Evo2 with TNF at a fixed 8 Mb per sample, averaging within each parent before averaging across the sample. | [Segment-length analysis](read_length_ablation/README.md) |

## Run with the published results

From the repository root, create the reporting environment once on Linux. These commands check the release and redraw Figs. 1–4 from the included tables.

```bash
conda create -n metagenome-report -c conda-forge python=3.12 numpy=2.5.3 matplotlib-base=3.11.1 scikit-learn=1.9.0
conda activate metagenome-report
python reproduce.py verify
python reproduce.py figures --output-dir ../paper_figures
```

To recompute PacBio scores from the included sample predictions, run `python reproduce.py pacbio --output-root ../pacbio_scores`. This writes separate summaries for matched depth and reduced test depth. The [result tables](results/README.md) and [plotting instructions](figures/README.md) also cover the supplementary figures.

## Run from reads

Run commands from the repository root in the [environment for the method](locks/README.md).

```bash
export BENCHMARK_REPO="$PWD"
export BENCHMARK_WORKSPACE=/path/to/benchmark-data
export PROJECT_ROOT="$BENCHMARK_WORKSPACE"
```

1. Start with the [ONT sample and BioProject table](metadata/README.md). [Prepare the forward fragments](raw_read_preparation/README.md), then run `python reproduce.py ont-subsets` to write the read IDs used at each depth.
2. Prepare the input for the model you want to run. [Evo2 models](embedding/README.md) embed the fragment sequences directly. The [TNF baseline](evo2_abmil/README.md) counts 4-mers in those sequences. [Taxonomy models](read_attention_taxonomy/README.md) use counts from Kraken2 classifications.
3. Train the [taxonomy classifiers](taxonomy/README.md) and the embedding-based models ([Evo2 ABMIL](evo2_abmil/README.md), [GMM soft assignment](gmm_anchor/README.md), [K-means with XGBoost](kmeans_xgb/README.md) and [K-means with LDA](kmeans_lda/README.md)). Once the fold predictions are available, `python reproduce.py core` summarizes the full-depth and depth-matched ONT results. After scoring the reduced-depth ONT test subsets, run `python reproduce.py ont-test-time`.
4. Prepare the PacBio reads independently, then apply the ONT models as shown above. The within-taxon and segment-length experiments can start as soon as their ONT inputs are ready.

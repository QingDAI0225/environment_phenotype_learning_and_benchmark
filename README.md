# Read-level sequence representations retain sample information in sparse metagenomes

This repository contains the code and results for [Read-level sequence representations retain sample information in sparse metagenomes](https://www.biorxiv.org/content/10.64898/2026.11.30.770276v1).

## Benchmark workflow

We train models to predict the source environment of a metagenome from Oxford Nanopore (ONT) reads. We evaluate them on held-out ONT BioProjects and on an independent PacBio dataset. Two further analyses use the ONT reads to test what the sequence reveals within a taxon and how much fragment length matters.

Read each figure from top to bottom. The purple blocks show which representations were compared in each experiment.

```mermaid
---
config:
  block:
    padding: 16
---
block-beta
    columns 5
    space h1["Fig. 1<br/>ONT read depth"] h2["Fig. 2<br/>Within-taxon prediction"] h3["Fig. 3<br/>Segment length"] h4["Fig. 4<br/>PacBio transfer"]
    i["Input"] ont["ONT 4-kb fragments"]:4
    space:2 taxa["Nine exact<br/>Kraken2 taxids"] lengths["250 bp, 1 kb, 2 kb, 4 kb"] pacbio["PacBio test samples"]
    r["Representation"] evo["Evo2 embeddings"]:4
    space tnf["4-mer frequencies (TNF)"]:3 space
    space kr1["Kraken2 taxon counts"] space:2 kr4["Kraken2 taxon counts"]
    m["Model fitting"] folds["Fit ONT models<br/>at each read depth"] perTax["Logistic regression<br/>within each taxon"] perLen["Logistic regression<br/>at each length"] transfer["Fig. 1 matched models<br/>or full ONT refit"]
    o["Output"] d1["Held-out macro-F1<br/>by depth"] d2["Balanced accuracy<br/>over chance"] d3["Macro-F1<br/>by segment length"] d4["Macro-F1 by depth<br/>Typical and Challenging"]
    i --> r
    r --> m
    m --> o
    classDef input fill:#e1eef9,stroke:#3c709b,color:#153754
    classDef representation fill:#eee7f6,stroke:#79599a,color:#382553
    classDef fit fill:#fbe8d6,stroke:#a85f22,color:#572f12
    classDef output fill:#dff1e7,stroke:#43805a,color:#173e29
    classDef heading fill:#f2f4f6,stroke:#a2abb4,color:#223342,font-weight:bold
    class h1,h2,h3,h4 heading
    class i,ont,taxa,lengths,pacbio input
    class r,evo,tnf,kr1,kr4 representation
    class m,folds,perTax,perLen,transfer fit
    class o,d1,d2,d3,d4 output
```

| Analysis | How the data are used | Run instructions |
| --- | --- | --- |
| ONT benchmark and read depth (Fig. 1) | Each outer fold trains on 125 BioSamples and tests on 25 from held-out BioProjects. In the depth-matched experiment, training and test samples contribute the same number of reads. In the reduced-test-depth experiment, training stays at 2,000 reads per sample. | [ONT model evaluation](evaluation/README.md) and [reduced test depth](evaluation/test_time_saturation/README.md) |
| Within-taxon prediction (Fig. 2) | For each of nine exact Kraken2 taxids, predict the environment of individual ONT fragments using Evo2 or tetranucleotide frequencies (TNF). Compare held-out performance with the distribution from permuting environment labels across BioProjects. | [Within-taxon analysis](within_taxon/README.md) |
| Segment length (Fig. 3) | Split the same ONT parent fragments into 250-bp, 1-kb, 2-kb or 4-kb segments. Compare Evo2 with TNF at a fixed 8 Mb per sample, averaging within each parent before averaging across the sample. | [Segment-length analysis](read_length_ablation/README.md) |
| PacBio transfer (Fig. 4) | The same ONT training design supplies the fold models for depth-matched testing. For reduced test depth, we refit on all 150 ONT samples at 2,000 reads per sample. Both experiments score Typical and Challenging samples separately (133 BioSamples from 85 BioProjects). | [PacBio preparation and prediction](pacbio_validation/external_test/README.md) and [full-core ONT refits](fullcore_refit/README.md) |

## Draw the figures from the published results

To draw Figs. 1–4 from the published tables, run these commands from the repository root on Linux.

```bash
conda create -n metagenome-report -c conda-forge python=3.12 numpy=2.5.3 matplotlib-base=3.11.1 scikit-learn=1.9.0
conda activate metagenome-report
python reproduce.py verify
python reproduce.py figures --output-dir ../paper_figures
```

To draw Fig. 4 from sample predictions, score them with `python reproduce.py pacbio --output-root ../pacbio_scores`, then run `python reproduce.py depth-figures --pacbio-scores ../pacbio_scores`. See the [result tables](results/README.md) and [plotting instructions](figures/README.md) for the supplementary figures.

## Run from reads

Run commands from the repository root in the [environment for the method](locks/README.md).

```bash
export BENCHMARK_REPO="$PWD"
export BENCHMARK_WORKSPACE=/path/to/benchmark-data
export PROJECT_ROOT="$BENCHMARK_WORKSPACE"
```

1. Start with the [ONT sample and BioProject table](metadata/README.md). [Prepare the forward fragments](raw_read_preparation/README.md), then run `python reproduce.py ont-subsets` to write the read IDs used at each depth.
2. Prepare the input for the model you want to run. [Evo2 models](embedding/README.md) embed the fragment sequences directly. The [TNF baseline](evo2_abmil/README.md) counts 4-mers in those sequences. [Taxonomy models](read_attention_taxonomy/README.md) use counts from Kraken2 classifications.
3. Train the [taxonomy classifiers](taxonomy/README.md) and the embedding-based models ([Evo2 ABMIL](evo2_abmil/README.md), [GMM soft assignment](gmm_soft_assignment/README.md), [K-means with XGBoost](kmeans_xgb/README.md) and [K-means with LDA](kmeans_lda/README.md)). Score the held-out samples at [reduced test depth](evaluation/test_time_saturation/README.md). Follow the [ONT evaluation instructions](evaluation/README.md) to pool the predictions across folds and produce Table 1 and the data for both ONT depth curves.
4. [Prepare the PacBio fragments and score the ONT models](pacbio_validation/external_test/README.md) for Fig. 4. The [within-taxon](within_taxon/README.md) and [segment-length](read_length_ablation/README.md) experiments use the ONT inputs from steps 1–2.

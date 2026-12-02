# ONT sequence-length ablation

The 150 ONT core BioSamples each contribute the same 2,000 4-kb parent fragments (8 Mb). `prepare_segments.py` partitions each parent into nonoverlapping fragments:

| Fragment length | Fragments per BioSample | Children per parent |
| ---: | ---: | ---: |
| 250 bp | 32,000 | 16 |
| 1 kb | 8,000 | 4 |
| 2 kb | 4,000 | 2 |
| 4 kb | 2,000 | 1 |

## Fig. 3. Segment length

```mermaid
---
config:
  flowchart:
    rankSpacing: 26
    nodeSpacing: 24
    padding: 9
    wrappingWidth: 240
---
flowchart TB
    seg["Same ONT parents split at<br/>250 bp, 1 kb, 2 kb or 4 kb"]
    evo["Evo2 embeddings"]
    tnf["4-mer frequencies (TNF)"]
    pool["Average within parents,<br/>then within samples"]
    fit["Logistic regression<br/>at each length"]
    out["Macro-F1 by segment length"]
    seg --> evo & tnf
    evo & tnf --> pool --> fit --> out
    classDef default fill:#e1eef9,stroke:#3c709b,color:#153754
```

## Features and evaluation

`cpu_features.py` calculates 136 reverse-complement-collapsed tetranucleotide frequencies using `dependencies/precompute_sample.py`. The 4-kb Evo2 features come from the [ONT parent-read embeddings](../embedding/README.md), matched by read ID. For shorter fragments, `embed_mean.py` uses `evo2_7b`, averages token embeddings at `blocks.20.mlp.l3` and L2-normalizes each fragment vector.

`aggregate_parents.py` averages child vectors within each parent, then averages the 2,000 parent vectors per sample. It verifies parent identities, intervals and child counts. Saved parent-level matrices have 2,000 rows per BioSample at every length.

`evaluate.py` uses the six BioProject-disjoint outer folds in `metadata/core_project_nested_splits.tsv`, with 125 training and 25 test BioSamples per fold. Every representation and length uses training-only `StandardScaler` and L2 logistic regression (`C=1`, `solver="lbfgs"`, `class_weight="balanced"`, `max_iter=10000`). Performance is pooled out-of-fold five-class macro-F1.

Uncertainty uses 2,000 paired bootstrap draws with seed 1729, resampling the 30 environment-specific groups in [bootstrap draw order](bootstrap_groups.tsv). The same draws are used for all contrasts. Interactions compare each representation's change from a shorter length to 4 kb. Their two-sided P values use the centered bootstrap distribution with an add-one correction.

## Reproduce the figure

```bash
python reproduce.py read-length-figure
```

`results/evaluation/` contains the scores, out-of-fold predictions, paired comparisons and interaction effects for Methods 4.7 and Fig. 3.

## Run from sequence inputs

Set `BENCHMARK_WORKSPACE` to the benchmark data directory. The example writes the features, predictions and summaries under `$READ_LENGTH_WORK`. The forward FASTAs default to `$BENCHMARK_WORKSPACE/ont_fastas`. Set `RUN_INDEX` to the [sample index](../embedding/README.md) written when preparing the ONT embeddings if you used another embedding directory.

```bash
export READ_LENGTH_WORK="$BENCHMARK_WORKSPACE/read_length"
python read_length_ablation/prepare_segments.py
python read_length_ablation/cpu_features.py --method tnf
python read_length_ablation/cpu_features.py --method evo2_cached
python read_length_ablation/aggregate_parents.py --method tnf
sbatch scheduler/site_examples/read_length_ablation/embed_array.slurm
```

After embedding completes:

```bash
python read_length_ablation/aggregate_parents.py --method evo2
python read_length_ablation/evaluate.py
python figures/plot_read_length.py
```

The full evaluation writes to `$READ_LENGTH_WORK/evaluation`. A single condition such as `--method tnf --lengths 250` writes to `evaluation_tnf_250/` under the same directory. Use `--out-dir` to choose a different location.

Use the Evo2 GPU environment for embedding and the benchmark ML environment for feature aggregation and evaluation. The embedding array has 450 tasks (three lengths by 150 BioSamples). Adapt the Slurm account, partition and environment paths to your cluster. Packed shorter-fragment embeddings require approximately 108 GB.

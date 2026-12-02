# ONT evaluation

Table 1 and Fig. 1 use predictions for the 150 held-out ONT BioSamples. Run from the repository root with `BENCHMARK_WORKSPACE` set to the directory where the models wrote their predictions.

## Fig. 1. ONT read depth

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
    ont["ONT 4-kb fragments"]
    evo["Evo2 embeddings"]
    tnf["4-mer frequencies (TNF)"]
    kr["Kraken2 taxon counts"]
    fit["Fit models in six<br/>BioProject folds"]
    a["Matched depth<br/>Held-out macro-F1"]
    b["Reduced test depth<br/>Held-out macro-F1"]
    ont --> evo & tnf & kr
    evo & tnf & kr --> fit
    fit --> a & b
    classDef default fill:#e1eef9,stroke:#3c709b,color:#153754
```

After the six outer folds finish at each training depth, pool their predictions to obtain one macro-F1 per training and test repeat.

```bash
analyses="$BENCHMARK_WORKSPACE/embedding_results/method_benchmark_data_20260503/analyses"
for method in taxonomy_xgb taxonomy_elastic_net taxonomy_abmil evo2_abmil gmm_soft_assignment; do
  python evaluation/aggregate_matched_depth.py --method "$method" --out-dir "$analyses/ont_matched_depth" || exit 1
done
```

The [taxonomy](../taxonomy/README.md) and [Evo2](../evo2_abmil/README.md) workflows produce the genus ABMIL, ten-seed ensemble and pooling-control scores. With those scores and the [reduced-test-depth predictions](test_time_saturation/README.md) in place, generate Table 1 and the two Fig. 1 data tables.

```bash
python reproduce.py core
python reproduce.py ont-test-time
```

For each taxonomy method and rank, `core` uses all six fold files. If none are present, it reads the complete pooled prediction table. If only some folds are present, it lists the missing folds.

For K-means + XGBoost, Table 1 and the confusion matrix use the six fold predictions directly and check their search settings. A results directory containing only the pooled predictions is also supported.

For K-means + LDA, Table 1 and the confusion matrix average over the nine combinations of three codebooks and three LDA fits per codebook.

Table 1 is in [results/tables](../results/tables/) and the depth summaries are in [results/ont_depth](../results/ont_depth/). See the [plotting commands](../figures/README.md) for Fig. 1 and the supplementary confusion matrices.

# PacBio external benchmark

The evaluation includes 133 BioSamples in two groups, 48 Typical and 85 Challenging. Each sample contributes 2,000 sampled 4-kb fragments.

## Fig. 4. PacBio transfer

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
    ont["ONT training fragments"]
    evo["Evo2 embeddings"]
    kr["Kraken2 taxon counts"]
    fit["Matched ONT models<br/>or 2,000-read ONT refit"]
    pb["133 PacBio test samples"]
    out["Macro-F1 by depth<br/>Typical and Challenging"]
    ont --> evo & kr
    evo & kr --> fit
    fit --> out
    pb --> out
    classDef default fill:#e1eef9,stroke:#3c709b,color:#153754
```

## Score the published predictions

Use the [reporting environment](../../locks/README.md) to score the published predictions from the repository root.

```bash
python reproduce.py pacbio --output-root ../pacbio_scores
python reproduce.py depth-figures --pacbio-scores ../pacbio_scores
```

For family XGBoost alone at reduced test depth, run

```bash
python reproduce.py pacbio --analysis test_time --methods xgb_family --output-root ../pacbio_scores
```

The summary is written to `../pacbio_scores/test_time/methods/xgb_family/summary.tsv`. Use `--analysis matched_depth` for depth-matched testing. To score your own TSV or gzipped TSV, add `--predictions PATH`. The scorer uses the methods present in that file unless you select them with `--methods`. For each selected method, include one prediction for each of the 133 evaluated BioSamples at every depth and repeat, in any row order.

- [Evaluation manifest](metadata/evaluation_groups.tsv)
- [Sample accessions](metadata/samples_publication.tsv) and [specimen notes with sources](metadata/specimen_notes.tsv)
- [Matched-depth results](results/matched_depth/)
- [Fixed-model test-time results](results/test_time/)

## Prepare and predict from PacBio reads

From the repository root, set `BENCHMARK_WORKSPACE` to the data directory. Select the BioSamples and download their runs:

```bash
pb="$BENCHMARK_WORKSPACE/pacbio_validation"
mkdir -p "$pb/external_test"
python reproduce.py pacbio-panel --output "$pb/external_test/evaluation_groups.tsv" --download-manifest "$pb/runs.tsv"
python pacbio_validation/download_final_data.py --manifest "$pb/runs.tsv" --output "$pb/downloads"
python pacbio_validation/verify_final_downloads.py --manifest "$pb/runs.tsv" --download-root "$pb/downloads"
for i in $(seq 1 150); do
  python pacbio_validation/scripts/sample_fastq_fragments.py --manifest "$pb/runs.tsv" --task-id "$i" --download-root "$pb/downloads" --out-dir "$pb/sampled_fragments" --resume || exit 1
done
python reproduce.py pacbio-inputs
```

You can restart the loop at run 1. It checks the compressed FASTQ, sampling settings, fragment FASTA and selection table before skipping a run.

1. For the taxonomy models, run `python reproduce.py pacbio-kraken --task-id I --db DB` with Kraken2 on the path, for I = 1–150. Use the same PlusPFP database as for ONT. For Evo2, pass `$pb/external_test/embedding/selected_runs_input.tsv` to [the embedding group builder](../../embedding/README.md) with `--out-dir "$pb/external_test/embedding"`. For the PacBio embedding array, set `EMBEDDING_ROOT=$pb/external_test/embedding`, `GROUP_INDEX=$EMBEDDING_ROOT/group_index.tsv`, `ANALYSIS_TAG=frag4000_pacbio2000` and `OUT_ROOT=$EMBEDDING_ROOT/blocks20_mlp_l3/$ANALYSIS_TAG/output_batch32`.
2. From `pacbio_validation/external_test/`, run `python test_time_saturation/prepare.py` to select the shared reads and compute taxonomy counts. For an embedding-only analysis, use `--sequence-only` with the fragment FASTAs. For the embedding models, run `python pack_embeddings.py` and `python test_time_saturation/verify_read_alignment.py` to check that the embedding rows match the fragment order.

### Depth-matched training and testing

Use the ONT models trained at the corresponding read depth. For the 2,000-read Evo2 models, fit each ONT fold with the [ONT trainer](../../evo2_abmil/embedding_depth_retrain/run.py), ordering samples by BioSample accession for PCA and training. From the repository root, with `RUN_INDEX` and `ASSET_MANIFEST` from the [embedding workflow](../../embedding/README.md), run:

```bash
analyses="$BENCHMARK_WORKSPACE/data/method_benchmark/analyses"
for fold in $(seq 1 6); do
  python evo2_abmil/embedding_depth_retrain/run.py --depth 2000 --outer-fold "$fold" \
    --align-main --sample-order biosample --run-index "$RUN_INDEX" --asset-manifest "$ASSET_MANIFEST" \
    --subset-manifest "$analyses/ont_read_subsets/subsets_2000.tsv" \
    --out-dir "$analyses/pacbio_matched_evo2" || exit 1
done
```

Run the predictors in `train_depth_matched_saturation/` for the methods of interest.

| Method | Predictor |
| --- | --- |
| Family XGBoost | `classical_ten_predict.py --method xgb_family` |
| Species elastic net | `classical_ten_predict.py --method enet_species` |
| Genus ABMIL | `genus_ten_predict.py` |
| Evo2 ABMIL | `evo2_ten_predict.py` |
| GMM soft assignment | `gmm_ten_predict.py --run-index "$RUN_INDEX"` |

Each predictor takes `--depth`, `--fold` and `--train-rep`. Use folds 1–6 at each depth, with repeats 1–10 below 2,000 reads and repeat 1 at 2,000 reads. From the predictor directory, run `python aggregate_ten.py` to score all five methods. To score just the taxonomy models, use `python aggregate_ten.py --methods xgb_family enet_species taxonomy_abmil_genus`.

After scoring all five methods, run the paired comparisons for Supplementary Tables S17 and S18 from the repository root.

```bash
python pacbio_validation/external_test/train_depth_matched_saturation/paired_method_comparisons.py
```

### Reduced test depth

[Fit the models on all 150 ONT samples](../../fullcore_refit/README.md). For embedding models, project the PacBio reads with `transform_pca.py --task-id I` from this directory (1–4 for Evo2 ABMIL, 5–10 for GMM).

From `test_time_saturation/`, run `taxonomy_members.py --method METHOD --task-id I` for tasks 1–18 for each of `xgb_family`, `enet_species` and `taxonomy_abmil_genus`. Run `gmm_members.py --task-id I` for tasks 1–18. Fig. 4 uses Evo2 seeds 1–3 in each fold, corresponding to tasks 1–3, 11–13, 21–23, 31–33, 41–43 and 51–53 of `evo2_members.py --task-id I`. Score the five plotted methods with

```bash
python aggregate.py --methods xgb_family enet_species taxonomy_abmil_genus \
  evo2_abmil_3seed gmm_soft_assignment
```

To draw Fig. 4 after scoring the five plotted methods in both experiments, run from the repository root:

```bash
panel="$BENCHMARK_WORKSPACE/pacbio_validation/external_test"
python reproduce.py depth-figures --pacbio-summaries \
  "$panel/train_depth_matched_saturation/summary.tsv" \
  "$panel/test_time_saturation/methods/enet_species+evo2_abmil_3seed+gmm_soft_assignment+taxonomy_abmil_genus+xgb_family/summary.tsv"
```

### Additional reduced-test-depth results

The seven-method summary also includes species ABMIL and the ten-seed Evo2 ABMIL ensemble. Fit the [species ABMIL models](../../fullcore_refit/README.md) and run their 18 prediction tasks with `taxonomy_members.py --method taxonomy_abmil_species --task-id I`. Complete Evo2 prediction tasks 1–60 and run `python aggregate.py` from `test_time_saturation/`. To plot from this summary, use `$panel/test_time_saturation/summary.tsv` as the second argument to `--pacbio-summaries`.

## Evaluation panel

| Environment | Typical samples / projects | Challenging samples / projects |
| --- | ---: | ---: |
| Gut | 21 / 12 | 20 / 16 |
| Marine | 19 / 17 | 21 / 5 |
| Soil | 5 / 3 | 20 / 19 |
| Wastewater | 3 / 1 | 19 / 14 |
| Freshwater | 0 / 0 | 5 / 1 |

Projects represented in multiple environments contribute to more than one row. The `evaluation_panel` column assigns BioSamples to the two groups used for scoring. Models predict all five environments. Macro-F1 averages the four environments represented in Typical and all five in Challenging.

## Evaluation protocol

Matched-depth evaluation applies ONT models trained at the corresponding PacBio fragment budget. Fixed-model evaluation uses models refitted on all 150 ONT core samples at 2,000 fragments and varies only the PacBio test input. Model fitting and preprocessing use ONT data. See Methods 4.8 and Supplementary Methods S3.

The [matched-depth results](results/matched_depth/) include BioProject bootstrap intervals and paired comparisons between methods.

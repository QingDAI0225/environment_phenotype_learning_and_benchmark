# PacBio external benchmark

The evaluation includes 133 BioSamples in two groups, 48 Typical and 85 Challenging. Each sample contributes 2,000 sampled 4-kb fragments.

## Plot and score the PacBio results

From the repository root, using the attention/reporting environment:

```bash
python reproduce.py depth-figures
python reproduce.py pacbio --output-root ../pacbio_scores
```

The first command draws the ONT and PacBio depth curves (Figs. 1 and 4). The second computes PacBio scores from the included predictions. To score your own predictions, add `--analysis matched_depth` or `--analysis test_time` and `--predictions PATH`.

- [Evaluation manifest](metadata/evaluation_groups.tsv)
- [Sample accessions](metadata/samples_publication.tsv) and [specimen notes with sources](metadata/specimen_notes.tsv)
- [Matched-depth results](results/matched_depth/)
- [Fixed-model test-time results](results/test_time/)

## Prepare and predict from PacBio reads

From the repository root, set `BENCHMARK_WORKSPACE` to the data directory. Select the BioSamples and download their runs:

```bash
pb="$BENCHMARK_WORKSPACE/pacbio_validation"
mkdir -p "$pb"
python reproduce.py pacbio-panel --output "$pb/evaluation_groups.tsv" --download-manifest "$pb/runs.tsv"
python pacbio_validation/download_final_data.py --manifest "$pb/runs.tsv" --output "$pb/downloads"
for i in $(seq 1 150); do
  python pacbio_validation/scripts/sample_fastq_fragments.py --manifest "$pb/runs.tsv" --task-id "$i" --download-root "$pb/downloads" --out-dir "$pb/sampled_fragments" || exit 1
done
python reproduce.py pacbio-inputs
```

1. For the taxonomy models, run `python reproduce.py pacbio-kraken --task-id I --db DB` with Kraken2 on the path, for I = 1–150. Use the same PlusPFP database as for ONT. For Evo2, pass `$pb/external_test/embedding/selected_runs_input.tsv` to [the embedding group builder](../../embedding/README.md) with `--out-dir "$pb/external_test/embedding"`. Submit all groups with `EMBEDDING_ROOT=$pb/external_test/embedding` and `ANALYSIS_TAG=frag4000_pacbio2000`.
2. From this directory, run `python test_time_saturation/prepare.py` to select the shared reads and compute taxonomy counts. For Evo2 or GMM alone, run `python test_time_saturation/prepare.py --sequence-only` with the prepared fragment FASTAs. For the embedding models, run `python pack_embeddings.py` and then `python test_time_saturation/verify_read_alignment.py` to align the embedding rows with those FASTAs.
3. For matched-depth testing, run the four predictors in `train_depth_matched_saturation/`: `classical_ten_predict.py` (family XGBoost and species elastic net), `genus_ten_predict.py`, `evo2_ten_predict.py` and `gmm_ten_predict.py`. Pass `--run-index "$RUN_INDEX"` to GMM. Each predictor takes `--depth`, `--fold` and `--train-rep`. Use folds 1–6 and repeats 1–10 at reduced depths. Use repeat 1 at 2,000 reads. Then run `aggregate_ten.py` from the same directory.
4. For fixed-model testing, [refit the models on the ONT core](../../fullcore_refit/README.md) and run `transform_pca.py` for tasks 1–10. Under `test_time_saturation/`, run `taxonomy_members.py` (tasks 1–18 per method), `evo2_members.py` (1–60) and `gmm_members.py` (1–18), then `aggregate.py`. These jobs score the same PacBio reads at every depth, including all 2,000 at full depth.

At the 2,000-read Evo2 endpoint for matched PacBio testing, the ONT samples were ordered by BioSample accession before PCA and training. For each fold, use the [ONT trainer](../../evo2_abmil/embedding_depth_retrain/run.py) with `--align-main --sample-order biosample --depth 2000`, the full-depth read IDs, and `--out-dir "$BENCHMARK_WORKSPACE/embedding_results/method_benchmark_data_20260503/analyses/pacbio_matched_evo2"`. The ONT depth analysis uses the trainer's project ordering.

## Evaluation panel

| Environment | Typical samples / projects | Challenging samples / projects |
| --- | ---: | ---: |
| Gut | 21 / 12 | 20 / 16 |
| Marine | 19 / 17 | 21 / 5 |
| Soil | 5 / 3 | 20 / 19 |
| Wastewater | 3 / 1 | 19 / 14 |
| Freshwater | 0 / 0 | 5 / 1 |

Projects represented in multiple environments contribute to more than one row. The manifest records the screening group in `source_panel` and the final group used for scoring in `evaluation_panel`. Macro-F1 averages four observed classes for Typical and five for Challenging. Both retain five-class model predictions.

## Evaluation protocol

Matched-depth evaluation applies ONT models trained at the corresponding PacBio fragment budget. Fixed-model evaluation uses models refitted on all 150 ONT core samples at 2,000 fragments and varies only the PacBio test input. Model fitting and preprocessing use ONT data. See Methods 4.8 and Supplementary Methods S3.

The [matched-depth results](results/matched_depth/) include BioProject bootstrap intervals and paired comparisons between methods.

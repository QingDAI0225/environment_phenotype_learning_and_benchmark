# Evo2 ABMIL

Train Evo2 ABMIL on the read embeddings using the six [ONT BioProject splits](../metadata/core_project_nested_splits.tsv). Build the read embedding manifest with `reference_source/environment_attention_optuna/workflow.py build-assets --run-index INDEX --output MANIFEST`. Pass `--asset-manifest MANIFEST --run-index INDEX --align-main` to the matched-depth training script.

| Analysis | How to run it |
| --- | --- |
| 2,000 reads per BioSample | Run `embedding_depth_retrain/run.py` with `--align-main --out-dir "$BENCHMARK_WORKSPACE/embedding_results/method_benchmark_data_20260503/analyses/ont_evo2_depth/units"`, the full-depth subset manifest and one task per fold, or use `scheduler/site_examples/evo2_abmil/embedding_depth_retrain/run_array.slurm` with `DEPTH_LIST=2000`. |
| Depth-matched training | Submit `scheduler/site_examples/evo2_abmil/embedding_depth_retrain/run_matched_9depth.slurm`, then `aggregate_matched.slurm` from the same directory. The array covers nine depths, six folds and ten training subsets. |
| Ten-seed ensembles | Submit `scheduler/site_examples/evo2_abmil/embedding_depth_retrain/extend_matched_ensemble.slurm` for array tasks 1–540. It fits seeds 4–10 for each selected configuration. The first three seeds are read from `matched_10_train`. See the [seed ensemble instructions](seed_ensemble/README.md) for full-depth runs. |
| Mean-pooling and TNF comparisons | Submit `scheduler/site_examples/evo2_abmil/embedding_depth_retrain/run_ablation_matched.slurm`, then `aggregate_ablation_matched.slurm` from the same directory. |

For TNF, first run `embedding_depth_retrain/precompute_tnf_sample.py` for task IDs 1–150 with `--metadata`, `--fasta-dir` and `--out-dir`. Each task computes features for one BioSample's 2,000 reads.

For example, fit the five-read model for outer fold 1 and training replicate 1 on a GPU. Use the run index and feature manifest produced by the [embedding step](../embedding/README.md). Add `--validate-only` to check the fold and read inputs before fitting.

```bash
analyses="$BENCHMARK_WORKSPACE/embedding_results/method_benchmark_data_20260503/analyses"
python evo2_abmil/embedding_depth_retrain/run_matched.py \
  --run-index "$RUN_INDEX" --asset-manifest "$ASSET_MANIFEST" \
  --subset-manifest "$analyses/ont_read_subsets/subsets_nine.tsv" \
  --out-dir "$analyses/ont_evo2_depth/matched_10_train" \
  --depth 5 --outer-fold 1 --train-replicate 1 --align-main --device cuda
```

# K-means features with XGBoost

For Table 1, the inner folds compare two feature sets at each of four codebook sizes. One feature set contains codeword frequencies. The other also includes distances to cluster centroids. From the repository root, use the K-means XGBoost environment and the `RUN_INDEX` from the [ONT embedding workflow](../embedding/README.md).

```bash
analyses="$BENCHMARK_WORKSPACE/embedding_results/method_benchmark_data_20260503/analyses"
model="$analyses/ont_kmeans_xgb"
combo=blocks20_mlp_l3:frag4000_reads2000
features=blocks20_mlp_l3/frag4000_reads2000
candidates=()
for k in 64 128 256 512; do
  python kmeans_xgb/kmeans/build_end_to_end_kmeans_feature_cache.py \
    --run-index "$RUN_INDEX" --combo "$combo" --k "$k" --out-dir "$model/abundance" || exit 1
  python kmeans_xgb/kmeans/build_centroid_diagnostic_feature_cache.py \
    --feature-cache-dir "$model/abundance" --combo "$combo" --k "$k" --out-dir "$model/centroids" || exit 1
  candidates+=(--candidate-dir "$model/abundance/$features/k${k}_shift0_feature_cache")
  candidates+=(--candidate-dir "$model/centroids/$features/k${k}_shift0_centroid_features")
done
python kmeans_xgb/kmeans/run_nested_cv.py "${candidates[@]}" --out-dir "$model/results"
```

Each fold records its candidate features, training and test inputs, search settings and seed. Repeating the command reuses matching folds. Table 1 uses the predictions for all 150 ONT BioSamples, with 25 from each of the six [held-out folds](../metadata/core_project_nested_splits.tsv).

To distribute training across jobs, run the same fit command with `--outer-fold 1` through `--outer-fold 6` and the same output directory. After all six finish, pool the predictions with

```bash
python kmeans_xgb/kmeans/aggregate_nested_cv.py --out-dir "$model/results"
```

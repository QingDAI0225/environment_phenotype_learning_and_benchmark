# K-means features with XGB

Build the abundance candidates with `kmeans/build_end_to_end_kmeans_feature_cache.py` using the Evo2 embeddings and run index. Pass its output root as `--feature-cache-dir` to `kmeans/build_centroid_diagnostic_feature_cache.py` to generate the centroid candidates. Pass the resulting candidate directories to `run_nested_cv.py`. The original cache inventory is recorded in `BENCHMARK_INPUTS.json`.

Output: nested-CV XGB selected configurations, six-fold held-out probabilities and aggregate predictions. `kmeans/aggregate_nested_cv.py` combines fold outputs.

Run: from the package root, use the K-means XGB environment and run `python kmeans_xgb/kmeans/run_nested_cv.py --candidate-dir CACHE_DIR --out-dir OUTPUT_DIR`, repeating `--candidate-dir` for each frozen candidate. The CLI also accepts `--outer-fold`, `--seed`, `--n-random-trials` and `--xgb-n-jobs`. Use the fixed cache, candidate list and values in the result manifest for the benchmark result.

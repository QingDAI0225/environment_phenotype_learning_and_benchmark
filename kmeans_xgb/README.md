# K-means features with XGB

**Input:** the SHA256-bound K-means feature-cache candidate directories. `kmeans/build_end_to_end_kmeans_feature_cache.py` records how candidate caches are built from frozen embeddings and the run index, but the classifier starts at the fixed cache recorded in `BENCHMARK_INPUTS.json`.

**Output:** nested-CV XGB selected configurations, six-fold held-out probabilities and aggregate predictions. `kmeans/aggregate_nested_cv.py` combines fold outputs.

**Run:** from the package root, use the K-means XGB environment and run `python kmeans_xgb/kmeans/run_nested_cv.py --candidate-dir CACHE_DIR --out-dir OUTPUT_DIR`, repeating `--candidate-dir` for each frozen candidate. The CLI also accepts `--outer-fold`, `--seed`, `--n-random-trials` and `--xgb-n-jobs`. Use the fixed cache, candidate list and values in the result manifest for the benchmark result. Building a fresh feature cache is a separate upstream run and is not covered by the fixed-cache classifier comparison.

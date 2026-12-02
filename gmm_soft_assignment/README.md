# GMM soft assignment

Build the ONT matrix from the Evo2 read embeddings using the GMM environment. Run from the repository root and set `BENCHMARK_WORKSPACE` to the base directory for the embedding paths in the index.

```bash
analyses="$BENCHMARK_WORKSPACE/embedding_results/method_benchmark_data_20260503/analyses"
packed="$analyses/ont_gmm_full_depth/assets/packed"
python reproduce.py gmm-pack --run-index "$RUN_INDEX" --out-dir "$packed"
python reproduce.py gmm \
  --packed-dir "$packed" --run-index "$RUN_INDEX" \
  --depth 5 --outer-fold 1 --train-replicate 1 \
  --subset-manifest "$analyses/ont_read_subsets/subsets_nine.tsv" \
  --out-dir "$analyses/ont_gmm_matched_depth/results"
```

Use the read-ID table produced by [the subset builder](../shared/README.md) for `--subset-manifest`. At 2,000 reads, omit this argument. The Slurm fit example uses Python from the active GMM environment. Set `GMM_PYTHON` to use a specific interpreter. The runner fits PCA on the training reads in each inner fold and again on the outer training fold. Use `--validate-only` to check the reads and BioProject splits before fitting.

For the full-depth ONT models, run [run_nested_cv.py](mixture_model/run_nested_cv.py) with `--model unsupervised` and the same packed directory. For each outer fold, run `--phase prewarm` to prepare PCA, `--phase inner --task-index N` for each task reported by `--print-task-count`, then `--phase refit` to fit the selected configuration and predict the held-out samples. Write each fold under `$analyses/ont_gmm_full_depth/results/unsupervised/` in a directory named `outer_fold_01` through `outer_fold_06`. Use `--pca-cache-dir "$analyses/ont_gmm_full_depth/assets/pca_cache"` for all six folds. The reduced-test-depth evaluation reads the models and PCA transforms from these locations.

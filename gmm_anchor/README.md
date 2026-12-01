# GMM soft assignment

Build the ONT matrix from the Evo2 read embeddings using the GMM environment. Run from the repository root and set `BENCHMARK_WORKSPACE` to the base directory for the embedding paths in the index.

```bash
python reproduce.py gmm-pack \
  --run-index metadata/core_run_index_subset.tsv --out-dir work/packed
python reproduce.py gmm \
  --packed-dir work/packed --run-index metadata/core_run_index_subset.tsv \
  --depth 5 --outer-fold 1 --train-replicate 1 \
  --subset-manifest work/subsets_nine.tsv --out-dir work/matched
```

Use the read-ID table produced by [the subset builder](../shared/README.md) for `--subset-manifest`. At 2,000 reads, omit this argument. The runner fits PCA on the training reads in each inner fold and again on the outer training fold. Use `--validate-only` to check the reads and BioProject splits before fitting.

For the full-depth models used by ONT test-time evaluation, run [run_nested_cv.py](anchor_allocation/run_nested_cv.py) with `--model unsupervised` and the same packed directory. For each outer fold, run `--phase prewarm`, then `--phase inner --task-index N` for each task reported by `--print-task-count`, then `--phase refit`. Use a separate `--out-dir` ending in `outer_fold_01` through `outer_fold_06`, and a shared `--pca-cache-dir`. The final step writes the fitted GMM members and held-out predictions. The matched runner also accepts these local PCA caches at full depth.

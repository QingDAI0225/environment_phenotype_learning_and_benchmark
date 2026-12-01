# K-means codebooks with LDA

Run from the repository root using the K-means LDA environment and the packed ONT matrix produced for [GMM soft assignment](../gmm_anchor/README.md). For example, build the first 64-codeword candidate for outer fold 1.

```bash
analyses="$BENCHMARK_WORKSPACE/embedding_results/method_benchmark_data_20260503/analyses"
python kmeans_lda/lda/build_fully_nested_codebooks.py \
  --packed-dir "$analyses/gmm_anchor_deterministic_v1/assets/packed" \
  --out-dir "$analyses/kmeans_lda_reproduction_v1/codebooks/codebook_rep_1/k64/outer_fold_1" \
  --outer-fold 1 --k 64 --seed 20261819 --sampling-seed 20260819 --batch-size 8192
```

The [Slurm example](../scheduler/site_examples/kmeans_lda/run_stage.slurm) builds the 72 codebooks, fits the nine codebook/LDA combinations and then aggregates their held-out predictions. Submit `STAGE=codebook` with array tasks 1–72, then `STAGE=fit` with tasks 1–9, then `STAGE=aggregate` once. The script uses the active Python environment and the packed directory in the example above. Set `PACKED_DIR` if you wrote the matrix elsewhere.

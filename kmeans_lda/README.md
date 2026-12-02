# K-means codebooks with LDA

K-means LDA and GMM soft assignment use the same packed ONT embedding matrix. Prepare it with `python reproduce.py gmm-pack` as shown in the [packing instructions](../gmm_soft_assignment/README.md). Then, from the repository root in the K-means LDA environment, build a 64-codeword candidate for outer fold 1.

```bash
analyses="$BENCHMARK_WORKSPACE/data/method_benchmark/analyses"
python kmeans_lda/lda/build_fully_nested_codebooks.py \
  --packed-dir "$analyses/ont_gmm_full_depth/assets/packed" \
  --out-dir "$analyses/ont_kmeans_lda/codebooks/codebook_rep_1/k64/outer_fold_1" \
  --outer-fold 1 --k 64 --seed 20261819 --sampling-seed 20260819 --batch-size 8192
```

The [Slurm example](../scheduler/site_examples/kmeans_lda/run_stage.slurm) builds the 72 codebooks, fits the nine codebook/LDA combinations and then aggregates their held-out predictions. Submit `STAGE=codebook` with array tasks 1–72, then `STAGE=fit` with tasks 1–9, then `STAGE=aggregate` once. The script uses the active Python environment and the packed directory in the example above. Set `PACKED_DIR` if you wrote the matrix elsewhere.

# ONT evaluation

This directory computes the ONT benchmark tables and read-depth summaries described in Methods 4.2 and 4.5. The [results](../results/) and [plotting scripts](../figures/) are included.

Set `BENCHMARK_WORKSPACE` to the data directory where the ONT models wrote their held-out predictions.

To draw Supplementary Fig. S1, run `python figures/plot_core_oof_confusion.py --output-prefix ../core_oof_confusion/matrix` from the repository root.

## Predictions and model files

The result tables suffice to redraw the figures. Rebuilding models requires the original reads, reference databases and model weights.

| Files read by a later step | How they are produced |
| --- | --- |
| Evo2 embeddings and the packed ONT matrix used by GMM and K-means LDA | [embed_group.py](../embedding/embed_group.py) writes the read embeddings. [prepare_packed_embeddings.py](../gmm_soft_assignment/mixture_model/prepare_packed_embeddings.py) reads them through the run index and writes `embeddings.npy`, `samples.tsv` and completion records. |
| GMM PCA cache | [run_nested_cv.py](../gmm_soft_assignment/mixture_model/run_nested_cv.py) with `--phase prewarm` writes `transformed.npy`, `samples.tsv`, `pca.npz` and `COMPLETE.json`. The full-depth runner can reuse these files. The matched-depth runner fits PCA directly from the training reads at the selected depth. |
| Full-core Evo2 ABMIL PCA for fixed-model PacBio inference | [build_embedding_pca_cache.py](../fullcore_refit/build_embedding_pca_cache.py) fits the scaler and PCA on ONT reads and writes the training features and `transform.pkl` used for PacBio projection. |
| K-means XGBoost candidate caches | The [abundance builder](../kmeans_xgb/kmeans/build_end_to_end_kmeans_feature_cache.py) writes `cache_manifest.tsv` and the fold-level inputs. The [centroid builder](../kmeans_xgb/kmeans/build_centroid_diagnostic_feature_cache.py) adds the candidate directories with `centroid_feature_manifest.tsv`. Both are accepted by `run_nested_cv.py --candidate-dir`. |
| ONT and PacBio model predictions | The method-specific training scripts save the ONT fold checkpoints. [Full-core refits](../fullcore_refit/) produce the members used for fixed-model PacBio testing. The [PacBio evaluation](../pacbio_validation/external_test/) contains the prediction and scoring scripts; its prediction tables are included. |

After fitting the six outer folds at each depth, pool their held-out predictions to obtain one macro-F1 per training and test repeat. Run the following for family XGBoost, species elastic net, species ABMIL, Evo2 ABMIL and GMM soft assignment.

```bash
analyses="$BENCHMARK_WORKSPACE/embedding_results/method_benchmark_data_20260503/analyses"
for method in taxonomy_xgb taxonomy_elastic_net taxonomy_abmil evo2_abmil gmm_soft_assignment; do
  python evaluation/aggregate_matched_depth.py --method "$method" --out-dir "$analyses/ont_matched_depth" || exit 1
done
```

The [taxonomy](../taxonomy/README.md) and [Evo2](../evo2_abmil/README.md) workflows score genus ABMIL, the ten-seed ensemble and the pooling controls. Once these summaries and the reduced-test-depth predictions are available, run the following from the repository root.

```bash
python reproduce.py core
python reproduce.py ont-test-time
```

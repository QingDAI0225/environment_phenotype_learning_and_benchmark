# Full-core refits for PacBio prediction

These helpers fit the selected model configurations on all 150 ONT core samples for fixed-model PacBio prediction. Matched-depth PacBio prediction uses the corresponding outer-fold ONT models.

Set `BENCHMARK_WORKSPACE` to the data directory. Write the refits to `$BENCHMARK_WORKSPACE/fullcore_models`. Set `BENCHMARK_FULLCORE` to use a different directory for both training and inference.

For fixed-model Evo2 ABMIL, `build_embedding_pca_cache.py --core-packed CORE --panel-packed PANEL --pca-dim DIM --out-dir CACHE` fits the scaler and PCA on the ONT core reads and projects the external panel. Run it for the selected PCA dimensions. `build_attention_members.py` prepares the three- and ten-seed task tables. Run `attention_member.py` with the ten-seed task table, `--modality embedding --method-name evo2_abmil_10seed` and `--out-root "$BENCHMARK_WORKSPACE/fullcore_models"` for tasks 1–60. The three-seed ensemble uses the first three members of each fold.

For GMM, use `build_gmm_pca.py FOLD --core-packed CORE --panel-packed PANEL` and the fold selections from `build_embedding_baseline_members.py`. `gmm_member.py` trains each member on the transformed core reads.

For the classical taxonomy models, `build_taxonomy_members.py` writes a task table for each rank and method under `fullcore_models/inputs`. Run `run_fullcore_final_train.py` for each task with its selected configuration (`--selected-trial`), seed (`--seed`), rank (`--rank-level`), the ONT count tables (`--summary-root`), and the ONT run index. Use `--model-type xgboost` for family XGBoost and `--model-type elastic_net --max-iter 20000` for species elastic net. Write the model to `fullcore_models/METHOD/members/member_FOLD_SEED/model`, where METHOD is `xgb_family` or `enet_species` and FOLD_SEED is the task's member ID (for example, `fold01_seed01`).

For example, fit the 512-component PCA on the ONT reads and project the PacBio reads into that space. Run this after packing the ONT and PacBio embeddings. The command writes both matrices and their shared transform under `pca_512/`.

```bash
analyses="$BENCHMARK_WORKSPACE/embedding_results/method_benchmark_data_20260503/analyses"
python fullcore_refit/build_embedding_pca_cache.py \
  --core-packed "$analyses/gmm_anchor_deterministic_v1/assets/packed" \
  --panel-packed "$BENCHMARK_WORKSPACE/pacbio_validation/external_test/packed_panel" \
  --pca-dim 512 --out-dir "$BENCHMARK_WORKSPACE/fullcore_models/embedding_pca_cache"
```

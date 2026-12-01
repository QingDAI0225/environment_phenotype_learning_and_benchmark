# GMM soft assignment

**Input:** packed frozen Evo2 read embeddings, run index, split, PCA cache and frozen read-ID subsets. `anchor_allocation/` contains the nested model code; `gmm_anchor_reproduction/run.py` is the fixed 2,000-fragment runner.

**Output:** six-fold held-out probabilities and predictions from the GMM soft-assignment classifier, plus lower-depth retrained models and 10 × 10 test-subset summaries. Outputs are written under `embedding_results/method_benchmark_data_20260503/analyses/gmm_anchor_training_ten_model_v3/` and its matched aggregate.

**Run:** the full-depth source is `gmm_anchor_reproduction/run.py`. For lower depths, `scheduler/site_examples/matched_10_train/fit.slurm` maps `DEPTH_SET=low9` and array tasks 1–540 to depth, outer fold and training replicate. After all units finish, aggregate the saved results under `analyses/matched_training_ten_model_v1/gmm_anchor`. For a single unit, `gmm_anchor_reproduction/run_matched.py` accepts `--depth`, `--outer-fold`, `--train-replicate`, `--packed-dir`, `--run-index`, `--subset-manifest`, `--reference-root`, `--pca-cache-dir` and `--out-dir`; `--validate-only` checks inputs. Restore the paths and environment named by the Slurm wrapper before scheduling on a login node.

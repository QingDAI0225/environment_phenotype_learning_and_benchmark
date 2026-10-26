# K-means codebooks with LDA

**Input:** packed Evo2 embeddings, the core run index and the K-means LDA Conda lock. `lda/build_fully_nested_codebooks.py` generates candidate codebooks, `lda/run_nested_cv.py` fits LDA, and `lda/aggregate_replications.py` combines runs.

**Output:** 72 codebook units covering three repetitions × four K values × six outer folds; nine LDA fits (three codebook repetitions × three LDA repetitions); final aggregate and prediction report. `manuscript_outputs/model_results/` contains the publication predictions and summary.

**Run:** `scheduler/site_examples/run_stage.slurm` has `STAGE=codebook`, `STAGE=fit` and `STAGE=aggregate`. On a DCC login node, after restoring its fixed `RUN_ROOT`, `CODE`, `PACKED` and Conda paths, submit a 1–72 codebook array, wait for completion, submit a 1–9 fit array, then the aggregate job. For example: `sbatch --array=1-72 --export=ALL,STAGE=codebook scheduler/site_examples/kmeans_lda/run_stage.slurm`; then use `--array=1-9 --export=ALL,STAGE=fit`; finally `--export=ALL,STAGE=aggregate`. Supply `-o` and `-e` paths under a created `slurm_logs/` directory when submitting. This method has no matched retraining series.

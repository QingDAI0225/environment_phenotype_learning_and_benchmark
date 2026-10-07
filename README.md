# Metagenomic environment benchmark

This repository contains the analysis code, fixed inputs, and results for a five-environment, 150-BioSample metagenomic read benchmark. The six BioProject-disjoint outer folds and five inner folds are specified in `metadata/core_project_nested_splits.tsv`. Full-depth models use 2,000 forward 4-kb reads per BioSample. Matched retraining uses depths 5, 10, 20, 50, 100, 300, 500, 1,000, and 1,500, with ten training subsets and ten test subsets per depth. The 2,000-read models provide the endpoint.

## Layout

| Directory | Input | Output | Run entry |
| --- | --- | --- | --- |
| `metadata/` | Core accessions and project assignments | Fixed sample/run/split tables | Read by all methods |
| `raw_read_preparation/` | SRA runs | 4-kb fragment FASTAs | `materialize_and_sample_array.slurm` |
| `shared/` | FASTA and sample manifests | Fixed depth/read subsets | `build_reproducible_saturation_subsets.py` |
| `embedding/` | Fragment FASTAs, Evo2 7B | Read embeddings | `build_embedding_groups.py`, `run_embedding_array.sh` |
| `read_attention_taxonomy/` | Fragment FASTAs, Kraken2 2.17.1 full PlusPFP | Per-read taxids and sample reports | `submit_full_pluspfp_replay.sh` |
| `taxonomy/` | Kraken reports and fixed split | XGB, elastic net and ABMIL predictions; matched-depth fits | `matched_depth_retrain/` |
| `evo2_abmil/` | Frozen embeddings and split | Three/ten-seed ABMIL, depth and ablation fits | `embedding_depth_retrain/`, `seed_ensemble/` |
| `gmm_anchor/` | Packed embeddings and PCA cache | GMM anchor predictions and matched-depth fits | `gmm_anchor_reproduction/`, `matched_10_train/` |
| `kmeans_xgb/` | Fixed K-means feature cache | Nested XGB predictions | `kmeans/run_nested_cv.py` |
| `kmeans_lda/` | Packed embeddings | K-means codebooks and nine LDA fits | `run_stage.slurm` |
| `fusion/` | Standalone models and frozen features | Feature/probability XGB and ABMIL fusion | `run_xgb_fusion.slurm`, ABMIL stages |
| `within_taxon/` | Taxids, embeddings, TNF and project labels | Nested probe and joint project permutation | `observed/`, `permutation/` |
| `challenging_panel/` | Frozen external ONT panel, full PlusPFP reports and current core selections | Full-core refits, external scores, project bootstrap and core-to-panel figure | `prepare_panel.py`, Slurm stages, `summarize_panel.py` |
| `pacbio_validation/` | Frozen PacBio accession panel and sampled 4-kb fragments | Cross-platform transfer predictions, project table and fixed-model test-depth curves | `scripts/sample_fastq_array.slurm`, `external_test/` |
| `manuscript_evaluation/` | Held-out predictions and depth aggregates | Main table, matched retraining and fixed-model test-time figures | `build_manuscript_results.py`, `test_time_saturation/aggregate.slurm` |
| `manuscript_outputs/` | Generated publication files | Tables, figures, OOF and control results | `collect_manuscript_outputs.py` |
| `locks/` | Explicit Conda package lists | Method software environments | `conda create --file ...` |

Each method directory has a README describing its inputs, outputs, and commands. `BENCHMARK_INPUTS.json` records source input paths, SHA256 values, seeds, and hashes for the metadata tables in this repository. `CODE_SHA256.tsv` lists script hashes. ONT result hashes are in `manuscript_outputs/RESULT_FILES.tsv`; PacBio result hashes are in `pacbio_validation/RESULT_SHA256.tsv`. Paths and checksums for embeddings, the Kraken reference, feature caches, and neural checkpoints are recorded in `BENCHMARK_INPUTS.json` and `pacbio_validation/external_test/INPUTS.json`. The six family XGBoost estimators used for test-time saturation are under `manuscript_outputs/model_results/`.

## Run and report

Set `PROJECT_ROOT` to the directory containing `git_export/`, `embedding_results/`, and the analysis inputs. Slurm wrappers write logs to `slurm_logs/`; create that directory before submission. Set the Slurm account and partition at submission time. Use the input hashes, read subsets, split, seeds, and Conda package lists specified by the manifests. Fixed-model test-time saturation commands are in `manuscript_evaluation/test_time_saturation/README.md`.

From `PROJECT_ROOT`, generate the tables and figures:

```bash
export PROJECT_ROOT="$(pwd)"
conda_envs/method_benchmark_ml_20260819_recovered/bin/python git_export/metagenomic_environment_benchmark_release/manuscript_evaluation/build_manuscript_results.py
conda_envs/method_benchmark_ml_20260819_recovered/bin/python git_export/metagenomic_environment_benchmark_release/manuscript_evaluation/plot_core_oof_confusion.py
conda_envs/method_benchmark_ml_20260819_recovered/bin/python git_export/metagenomic_environment_benchmark_release/manuscript_evaluation/export_overleaf_core_table.py
conda_envs/method_benchmark_ml_20260819_recovered/bin/python git_export/metagenomic_environment_benchmark_release/manuscript_evaluation/test_time_saturation/aggregate.py
conda_envs/method_benchmark_ml_20260819_recovered/bin/python git_export/metagenomic_environment_benchmark_release/manuscript_evaluation/plot_kraken_classified_fraction.py
conda_envs/method_benchmark_ml_20260819_recovered/bin/python git_export/metagenomic_environment_benchmark_release/manuscript_evaluation/plot_within_taxon_metric_comparison.py
conda_envs/method_benchmark_ml_20260819_recovered/bin/python git_export/metagenomic_environment_benchmark_release/manuscript_evaluation/collect_manuscript_outputs.py
```

`manuscript_evaluation/refresh_release.slurm` runs the main-table, confusion-matrix, saturation, and collection steps and checks the result hashes.

The full main table reports 18 methods. `core_main_table_overleaf.tex` contains 12 manuscript rows, including genus taxonomy ABMIL, genus-based XGBoost and ABMIL fusion, and Evo2 ABMIL with three and ten seeds. The full rank table also reports species ABMIL. The matched-retraining and test-time figures use the same ten-depth grid. Test-time saturation holds the 2,000-read models fixed and uses the same lower-depth test read IDs across methods. `evo2_abmil/embedding_depth_retrain/extend_matched_ensemble.slurm` fits seeds 4–10 at the nine lower depths; `aggregate_matched_10seed.slurm` summarizes them.

`challenging_panel/` contains the 50-sample ONT external-test workflow and project-level results. `pacbio_validation/` contains the PacBio accession selection, processing and external-test workflows, 131-sample evaluation table, and test-depth subsets.

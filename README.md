# Metagenomic environment benchmark

This repository contains the analysis code, fixed inputs, and results for a five-environment, 150-BioSample metagenomic read benchmark. The six BioProject-disjoint outer folds and five inner folds are specified in `metadata/core_project_nested_splits.tsv`. Full-depth models use 2,000 forward 4-kb reads per BioSample. Matched retraining uses depths 5, 10, 20, 50, 100, 300, 500, 1,000, and 1,500, with ten training subsets and ten test subsets per depth. The 2,000-read models provide the endpoint.

## Directory guide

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

## What the main files do

### Sample and read preparation

- [`metadata/core_samples.tsv`](metadata/core_samples.tsv) identifies the 150 core BioSamples and their environments. [`metadata/core_run_index_subset.tsv`](metadata/core_run_index_subset.tsv) connects them to source runs; [`metadata/core_project_nested_splits.tsv`](metadata/core_project_nested_splits.tsv) fixes the six outer and five inner BioProject-disjoint folds.
- [`raw_read_preparation/materialize_and_sample_array.slurm`](raw_read_preparation/materialize_and_sample_array.slurm) prepares fixed-length fragment FASTAs from the selected source runs. [`raw_read_preparation/organize_by_biosample.py`](raw_read_preparation/organize_by_biosample.py) groups those fragments for the model workflows.
- [`shared/build_sampled_read_id_manifest.py`](shared/build_sampled_read_id_manifest.py) records read identities. [`shared/build_reproducible_saturation_subsets.py`](shared/build_reproducible_saturation_subsets.py) selects the shared reads used at each lower depth by every comparable method.

### Read-level representations

- [`embedding/build_embedding_groups.py`](embedding/build_embedding_groups.py) batches the fragment FASTAs. [`embedding/embed_group.py`](embedding/embed_group.py) computes Evo2 read embeddings; [`embedding/run_embedding_array.sh`](embedding/run_embedding_array.sh) submits the grouped jobs.
- [`read_attention_taxonomy/submit_full_pluspfp_replay.sh`](read_attention_taxonomy/submit_full_pluspfp_replay.sh) schedules the full PlusPFP Kraken2 reference and per-read classifications. [`read_attention_taxonomy/audit_per_read_kraken2.py`](read_attention_taxonomy/audit_per_read_kraken2.py) checks that classified reads and sample reports match the input FASTAs.

### Standalone models and fusion

- [`taxonomy/taxonomy/prepare_kraken2_benchmark_inputs.py`](taxonomy/taxonomy/prepare_kraken2_benchmark_inputs.py) turns Kraken2 reports into rank-specific model inputs. [`taxonomy/matched_depth_retrain/classical.py`](taxonomy/matched_depth_retrain/classical.py) fits XGBoost or elastic net; [`taxonomy/matched_depth_retrain/taxonomy_abmil.py`](taxonomy/matched_depth_retrain/taxonomy_abmil.py) fits taxonomy ABMIL. Their Slurm wrappers cover the 2,000-read baseline and nine lower depths.
- [`evo2_abmil/embedding_depth_retrain/run.py`](evo2_abmil/embedding_depth_retrain/run.py) fits the full-depth Evo2 ABMIL model. [`evo2_abmil/seed_ensemble/aggregate.py`](evo2_abmil/seed_ensemble/aggregate.py) combines seed predictions. [`evo2_abmil/embedding_depth_retrain/run_matched.py`](evo2_abmil/embedding_depth_retrain/run_matched.py) fits lower depths; the same directory holds the mean-pooling and TNF ablation runners.
- [`gmm_anchor/gmm_anchor_reproduction/run.py`](gmm_anchor/gmm_anchor_reproduction/run.py) runs full-depth GMM anchor allocation; [`gmm_anchor/matched_10_train/fit.slurm`](gmm_anchor/matched_10_train/fit.slurm) runs its lower-depth fits. [`kmeans_xgb/kmeans/run_nested_cv.py`](kmeans_xgb/kmeans/run_nested_cv.py) fits XGBoost on the frozen K-means feature cache. [`kmeans_lda/run_stage.slurm`](kmeans_lda/run_stage.slurm) builds codebooks, fits LDA, and aggregates its nine runs.
- [`fusion/run_xgb_fusion.py`](fusion/run_xgb_fusion.py) fits the XGBoost feature and probability candidates. [`fusion/abmil_joint/`](fusion/abmil_joint/) builds the ABMIL candidates; [`fusion/select_abmil_fusion.py`](fusion/select_abmil_fusion.py) selects a strategy within each outer fold. [`fusion/aggregate_fusion.py`](fusion/aggregate_fusion.py) assembles the held-out results. Both model families can select the taxonomy-only or embedding-only predictor.

### Controls and external panels

- [`within_taxon/observed/`](within_taxon/observed/) fits the nested environment probes within fixed taxa. [`within_taxon/permutation/`](within_taxon/permutation/) computes the joint BioProject-level permutation null for Evo2 and TNF, assigning the same permuted environment to a BioProject across all taxa.
- [`challenging_panel/prepare_panel.py`](challenging_panel/prepare_panel.py) validates the independent ONT panel. Its method runners refit selected configurations on the core samples; [`challenging_panel/summarize_panel.py`](challenging_panel/summarize_panel.py) and [`challenging_panel/project_breakdown.py`](challenging_panel/project_breakdown.py) report overall and BioProject-level outcomes.
- [`pacbio_validation/scripts/`](pacbio_validation/scripts/) selects PacBio samples and samples 4-kb fragments. [`pacbio_validation/external_test/`](pacbio_validation/external_test/) computes their taxonomy and embedding features, applies the ONT-trained models, and reports panel and test-time depth results.

### Tables and figures

- [`manuscript_evaluation/build_manuscript_results.py`](manuscript_evaluation/build_manuscript_results.py) assembles the main table and matched-retraining figure. [`manuscript_evaluation/plot_core_oof_confusion.py`](manuscript_evaluation/plot_core_oof_confusion.py) makes confusion matrices from the same held-out predictions.
- [`manuscript_evaluation/test_time_saturation/`](manuscript_evaluation/test_time_saturation/README.md) evaluates the fixed 2,000-read models on shared lower-depth test reads. [`manuscript_evaluation/plot_kraken_classified_fraction.py`](manuscript_evaluation/plot_kraken_classified_fraction.py) makes the classification coverage figure; [`manuscript_evaluation/plot_within_taxon_metric_comparison.py`](manuscript_evaluation/plot_within_taxon_metric_comparison.py) makes the within-taxon accuracy and macro-F1 figures.
- [`manuscript_evaluation/collect_manuscript_outputs.py`](manuscript_evaluation/collect_manuscript_outputs.py) collects verified tables, figures, and prediction records into [`manuscript_outputs/`](manuscript_outputs/README.md).

Each method directory has a README describing its inputs, outputs, and commands. `BENCHMARK_INPUTS.json` records source input paths, SHA256 values, seeds, and hashes for the metadata tables in this repository. `CODE_SHA256.tsv` lists script hashes. ONT result hashes are in `manuscript_outputs/RESULT_FILES.tsv`; PacBio result hashes are in `pacbio_validation/RESULT_SHA256.tsv`. Paths and checksums for embeddings, the Kraken reference, feature caches, and neural checkpoints are recorded in `BENCHMARK_INPUTS.json` and `pacbio_validation/external_test/INPUTS.json`. The six family XGBoost estimators used for test-time saturation are under `manuscript_outputs/model_results/`.

## Run and report

Set `PROJECT_ROOT` to the directory containing `git_export/`, `embedding_results/`, and the analysis inputs. Slurm wrappers write logs to `slurm_logs/`; create that directory before submission. Set the Slurm account and partition at submission time. Use the input hashes, read subsets, split, seeds, and Conda package lists specified by the manifests. Fixed-model test-time saturation commands are in `manuscript_evaluation/test_time_saturation/README.md`.

After activating the reporting Python environment, generate the tables and figures from `PROJECT_ROOT`:

```bash
export PROJECT_ROOT="$(pwd)"
python git_export/metagenomic_environment_benchmark_release/manuscript_evaluation/build_manuscript_results.py
python git_export/metagenomic_environment_benchmark_release/manuscript_evaluation/plot_core_oof_confusion.py
python git_export/metagenomic_environment_benchmark_release/manuscript_evaluation/export_overleaf_core_table.py
python git_export/metagenomic_environment_benchmark_release/manuscript_evaluation/test_time_saturation/aggregate.py
python git_export/metagenomic_environment_benchmark_release/manuscript_evaluation/plot_kraken_classified_fraction.py
python git_export/metagenomic_environment_benchmark_release/manuscript_evaluation/plot_within_taxon_metric_comparison.py
python git_export/metagenomic_environment_benchmark_release/manuscript_evaluation/collect_manuscript_outputs.py
```

`manuscript_evaluation/refresh_release.slurm` runs the main-table, confusion-matrix, saturation, and collection steps and checks the result hashes.

The full main table reports 18 methods. `core_main_table_overleaf.tex` contains 12 manuscript rows, including genus taxonomy ABMIL, genus-based XGBoost and ABMIL fusion, and Evo2 ABMIL with three and ten seeds. The full rank table also reports species ABMIL. The matched-retraining and test-time figures use the same ten-depth grid. Test-time saturation holds the 2,000-read models fixed and uses the same lower-depth test read IDs across methods. `evo2_abmil/embedding_depth_retrain/extend_matched_ensemble.slurm` fits seeds 4–10 at the nine lower depths; `aggregate_matched_10seed.slurm` summarizes them.

`challenging_panel/` contains the 50-sample ONT external-test workflow and project-level results. `pacbio_validation/` contains the PacBio accession selection, processing and external-test workflows, 131-sample evaluation table, and test-depth subsets.

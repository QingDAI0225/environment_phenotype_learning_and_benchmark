# External ONT challenging panel

This workflow evaluates the frozen 50-BioSample ONT panel, covering 15 source BioProjects and ten samples in each of five environments. No panel label is used for model or hyperparameter selection. The training set contains the same 150 core BioSamples as the 2,000-fragment main table, with no shared BioSample or source BioProject. Final configurations come from the accepted current 2,000-fragment core results.

## Inputs and stages

| Stage | Input | Output | Script |
| --- | --- | --- | --- |
| Panel identity | `metadata/core_samples.tsv`, `metadata/outer_panel_samples.tsv`, 50 frozen 2,000-read FASTAs | `taxonomy/kraken2_frag4000_biosample_manifest.tsv`, input SHA256 audit | `prepare_panel.py` |
| Taxonomy | Kraken2 2.17.1, full PlusPFP `k2_pluspfp_20260226` | 50 per-read numeric taxid files, reports, rank summaries | `classify_panel.slurm`, `summarize_taxonomy.slurm` |
| Configuration freeze | Current 2,000-fragment nested selections | Member TSVs with selected source SHA256, fold and seed | `build_taxonomy_members.py`, `build_attention_members.py`, `build_embedding_baseline_members.py` |
| Taxonomy classical | Current full PlusPFP core summaries and panel rank summaries | XGB and elastic-net full-core models and panel probabilities at family, genus and species ranks | `taxonomy_member.slurm` |
| Taxonomy ABMIL | Current converted core rank reports and converted panel reports | Three-seed family, genus and species full-core refits and panel probabilities | `convert_abmil_rank_reports.slurm`, `attention_member.slurm` |
| Evo2 ABMIL | Packed read embeddings and training-only PCA cache | Three-seed and ten-seed panel probabilities | `adopt_evo2_abmil.py`, `attention_member.slurm` |
| GMM anchors | Packed embeddings, current source PCA/GMM functions | Training-only full-core PCA, three-seed GMM refits and panel probabilities | `build_gmm_pca.slurm`, `gmm_member.slurm` |
| K-means XGB and LDA | Packed embeddings and current fold selections | Full-core codebook/classifier refits and panel probabilities | `embedding_baseline_member.slurm` |
| Results | All member probabilities and current core table | External summary, paired BioProject bootstrap, core-to-panel figure | `aggregate.slurm`, `summarize_panel.slurm` |

The output root is `embedding_results/method_benchmark_data_20260503/analyses/challenging_panel_current_v1/`. Slurm logs are under its `slurm_logs/` directory. `taxonomy_jobs.tsv` lists this run's actual job IDs and dependencies. The panel reports use the full PlusPFP reference. The 50 FASTAs and packed panel embeddings are fixed, SHA-audited source assets. `prepare_panel.py` checks sample and project isolation, the Kraken reference identity and each FASTA's 2,000 reads.

The six independently selected outer-fold configurations are refitted on all 150 core samples and their probabilities averaged on the panel. XGB, elastic net, taxonomy ABMIL, Evo2 ABMIL and GMM use three fixed refits per configuration. Evo2 ABMIL also has a separate ten-seed sensitivity estimator. `adopt_evo2_abmil.py` verifies candidate, model, prediction, packed-input and PCA cache hashes for seeds 1–3 before indexing their probabilities. Seeds 4–10 are trained with the same source functions and candidate manifest.

K-means LDA retains the nine codebook/topic replications used in the current main table. Its external point estimate and BioProject bootstrap average nine separately scored six-configuration refits. The 54-member probability ensemble is retained as a separate diagnostic. All panel summaries use the same 50 sample IDs and class order. The paired bootstrap resamples source BioProjects within environments with 2,000 fixed draws and seed 1729; its interval is conditional on these trained models and selected panel projects.

## Run

From the project root, first prepare inputs and selections:

```bash
python git_export/metagenomic_environment_benchmark_release/challenging_panel/prepare_panel.py
python git_export/metagenomic_environment_benchmark_release/challenging_panel/build_taxonomy_members.py
python git_export/metagenomic_environment_benchmark_release/challenging_panel/build_attention_members.py
python git_export/metagenomic_environment_benchmark_release/challenging_panel/build_embedding_baseline_members.py
```

Submit `classify_panel.slurm` as a `1-50` array with output and error paths in `slurm_logs/`. `submit_taxonomy.sh <Kraken-array-job-id>` queues rank summaries, all taxonomy XGB/elastic-net refits and their aggregations. Submit `convert_abmil_rank_reports.slurm` after the rank summary job, then three `attention_member.slurm` arrays with `METHOD=taxonomy_abmil_family|genus|species` and matching `RANK`. The Evo2 ten-seed `attention_member.slurm` array uses `METHOD=evo2_abmil_10seed` and only task indices `4-10,14-20,24-30,34-40,44-50,54-60`; seeds 1–3 are already indexed by `adopt_evo2_abmil.py`.

For GMM, run `build_gmm_pca.slurm` as a `1-6` array and then `gmm_member.slurm` as a `1-18` array. For K-means XGB and LDA, run `embedding_baseline_member.slurm` with `METHOD=kmeans_xgb` over `1-18` and `METHOD=kmeans_lda` over `1-54`. Run `aggregate.slurm` for each method after its members; set `SEEDS_PER_CONFIG=9` for LDA and `10` for ten-seed Evo2 ABMIL. Finally run `summarize_panel.slurm` after the eight primary and ten-seed sensitivity aggregations. Use `--dependency=afterok:<job-id>` for each dependency. The final table, bootstrap and figure paths are `manuscript/tables/challenging_panel_current.tsv`, `manuscript/tables/challenging_panel_project_bootstrap_current.tsv` and `manuscript/figures/core_challenging_panel_shift_current.{png,pdf}`.

## Project-level error table

`project_breakdown.py` reads the final per-sample external predictions, the frozen 50-sample panel manifest and `metadata/outer_panel_project_descriptions.tsv`. It writes a 15-BioProject table in TSV and landscape LaTeX, plus exact method-by-project counts and a SHA256 audit under `manuscript/tables/`. For K-means LDA it reconstructs each of the nine separately scored six-configuration predictions from the archived 54 member files. Project cells report mean counts over those nine replications; the 450-row replication-prediction table records the underlying assignments.

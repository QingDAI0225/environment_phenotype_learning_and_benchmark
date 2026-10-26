# Core sample metadata

- `core_samples.tsv`: 150 ONT BioSamples and embedding paths relative to `PROJECT_ROOT`.
- `core_samples_publication.tsv`: sample accessions with groups named `Group 1`–`Group 6` within each environment.
- `core_groups.tsv`: group numbers, outer folds and source BioProjects.
- `core_run_index_subset.tsv`: BioSample-to-run mapping.
- `core_project_nested_splits.tsv`: six outer and five inner BioProject-disjoint folds.

Model workflows read these files directly. Input checksums are listed in `BENCHMARK_INPUTS.json`.

# Core sample metadata

**Input:** none; these are frozen benchmark inputs.

**Files:** `core_samples.tsv` lists the 150 core BioSamples and embedding paths relative to `PROJECT_ROOT`. `core_samples_minimal.tsv` contains publication identifiers. `core_run_index_subset.tsv` maps each core BioSample to its source run. `core_project_nested_splits.tsv` fixes six outer and five inner BioProject-disjoint folds.

**Output:** none. Model scripts read these TSVs directly. The split checksum is recorded in `BENCHMARK_INPUTS.json`; use the same BioSample and read identities for model fitting.

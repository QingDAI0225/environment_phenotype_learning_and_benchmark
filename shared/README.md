# Shared manifests and helpers

**Input:** core sample/FASTA manifest and, for an identical run, the frozen read-ID manifest recorded in `../BENCHMARK_INPUTS.json`.

**Output:** depth-specific read-ID subsets and common path/run-index tables. `build_sampled_read_id_manifest.py` and `rebuild_core_run_index.py` prepare upstream indices; `method_benchmark_common.py` supplies shared model helpers. `scheduler/site_examples/path_config.sh` and `scheduler/site_examples/resolve_method_benchmark_env.sh` resolve project paths and software environments.

**Run:** the lower-depth jobs read the fixed `subsets_nine.tsv` directly. To rebuild the subset file from the same read IDs, use:

```bash
python shared/build_reproducible_saturation_subsets.py \
  --input-manifest INPUT.tsv --read-id-manifest READ_IDS.tsv \
  --output-dir OUTPUT_DIR --base-seed 1729
```

Run this from the package root and compare the generated SHA256 with `BENCHMARK_INPUTS.json` before fitting. Use `--base-seed 1729` for the benchmark subsets.

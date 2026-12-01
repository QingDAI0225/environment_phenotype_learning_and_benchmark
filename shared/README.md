# ONT read subsets

Run `python reproduce.py ont-subsets` to write the read IDs used in the benchmark. The nine reduced depths have ten subsets each per BioSample. At full depth each replicate contains all 2,000 reads. The command prints the two output paths. Use `--output-dir DIR` to choose their location.

To extract the corresponding FASTAs, run `shared/build_reproducible_saturation_subsets.py` with the sample table (`--input-manifest`), the read IDs (`--read-id-manifest`) and an output directory (`--output-dir`). Use `--k-list 2000` with the full-depth table.

Run `python shared/rebuild_core_run_index.py --workspace WORKSPACE --output INDEX.tsv` to write a sample index with the local embedding paths.

For example, write both read-ID tables to a chosen directory and inspect the first records.

```bash
python reproduce.py ont-subsets --output-dir "$BENCHMARK_WORKSPACE/read_ids"
head -n 4 "$BENCHMARK_WORKSPACE/read_ids/subsets_nine.tsv"
```

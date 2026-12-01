# ONT read preparation

Set `OUT_DIR` to the fragment output directory. The array reads the accessions from `metadata/core_samples.tsv`. Submit `scheduler/site_examples/raw_read_preparation/materialize_and_sample_array.slurm` with one task per run. It writes the 4-kb fragments used in the benchmark.

Keep the forward fragment from each read and group the FASTAs by BioSample. The per-read Kraken2 workflow checks the resulting 150 files against the published fragment checksums.

```bash
python raw_read_preparation/filter_shift0_only.py --source-dir "$OUT_DIR" --destination-dir "$BENCHMARK_WORKSPACE/ont_forward"
python raw_read_preparation/organize_by_biosample.py --sample-manifest metadata/core_samples.tsv --source-dir "$BENCHMARK_WORKSPACE/ont_forward" --destination-dir "$BENCHMARK_WORKSPACE/ont_fastas"
```

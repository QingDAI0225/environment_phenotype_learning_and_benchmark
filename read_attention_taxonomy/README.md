# Per-read Kraken2 classification

From the repository root, run `bash scheduler/site_examples/read_attention_taxonomy/submit_full_pluspfp.sh` on Slurm. Set `BENCHMARK_WORKSPACE` to the data directory and `KRAKEN2_IMAGE` to the Kraken2 container. The workflow uses the 150 BioSample FASTAs in `$BENCHMARK_WORKSPACE/ont_fastas`. To use another FASTA directory, set `SOURCE_FASTAS`.

The jobs prepare the full PlusPFP reference dated February 26, 2026, verify the FASTAs against [their checksums](../metadata/core_fasta_md5.tsv), and classify all 300,000 reads. Each sample has a numeric taxid file in `classifications/` and a Kraken2 report in `reports/`. The output directory defaults to `embedding_results/method_benchmark_data_20260503/analyses/ont_kraken2` under the workspace.

Set `ONT_KRAKEN_ROOT` to choose the classification output directory used by the taxonomy analyses.

After classification completes, build the taxonomy model inputs from the [ONT read subsets](../shared/README.md). The 150 sample tasks may run in parallel.

```bash
for stage in 2000 low9; do
  python read_attention_taxonomy/build_depth_reports.py --stage "$stage" --shard || exit 1
  for i in $(seq 1 150); do
    python read_attention_taxonomy/build_depth_reports.py --stage "$stage" --sample-index "$i" || exit 1
  done
  python read_attention_taxonomy/build_depth_reports.py --stage "$stage" --finalize || exit 1
done
```

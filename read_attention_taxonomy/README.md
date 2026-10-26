# Per-read Kraken2 classification

**Input:** the same 150 × 2,000 forward 4-kb fragments, the audited FASTA MD5 manifest, Kraken2 2.17.1 and the full PlusPFP 2026-02-26 reference (`https://genome-idx.s3.amazonaws.com/kraken/k2_pluspfp_20260226.tar.gz`). The reference's `REFERENCE_COMPLETE.json` is SHA-bound in `BENCHMARK_INPUTS.json`.

**Output:** a Kraken2 classification record and numeric taxid for each read, sample reports, input/reference audits and completion marker. Taxonomy models and within-taxon probes consume these files.

**Run:** set `PROJECT_ROOT`, `DATA_ROOT`, `OUT_DIR`, `DB_ROOT`, `SOURCE_FASTAS`, `MD5_MANIFEST`, and `OLD_REPORT_REMOTE`, then run `bash scheduler/site_examples/read_attention_taxonomy/submit_full_pluspfp_replay.sh` from a Slurm login node. The wrapper schedules reference preparation, per-read classification, and output auditing. It records job IDs in `jobs.tsv` and writes Slurm logs under the output directory.

# Evo2 read embeddings

**Input:** sampled fragment FASTAs and the official Evo2 7B Light installation (7B models, no Transformer Engine). `build_embedding_groups.py` accepts either `--sampled-fasta-dir` or `--input-manifest` and requires `--out-dir`.

**Output:** group manifests, one read embedding array per group/read, status records and downstream embedding asset manifests. The benchmark uses the stored embedding arrays tied to the FASTA read IDs; it does not regenerate them during model fitting.

**Run:** create groups with `python embedding/build_embedding_groups.py --sampled-fasta-dir FASTA_DIR --out-dir GROUP_DIR` from the repository root. Set the model and output paths used by `run_embedding_array.sh`, then submit the embedding array. `embed_group.py --help` lists the direct Python interface. Match the generated embedding manifest to the input hashes in `BENCHMARK_INPUTS.json`.

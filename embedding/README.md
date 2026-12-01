# Evo2 read embeddings

Run Evo2 7B on the forward fragments and extract layer `blocks.20.mlp.l3`. From the repository root, prepare the ONT inputs with

```bash
python embedding/build_embedding_groups.py --sampled-fasta-dir "$BENCHMARK_WORKSPACE/ont_forward" --fasta-suffix .fragments.fasta --out-dir "$BENCHMARK_WORKSPACE/ont_embedding"
```

Set `EMBEDDING_ROOT` to this output directory, `GROUP_INDEX` to its generated `group_index.tsv`, `EVO2_CONTAINER` to the Evo2 image, and `OUT_ROOT` to the directory for the per-run embeddings. Submit [the embedding array](../scheduler/site_examples/embedding/run_embedding_array.sh) with one task per group. Pass `--input-manifest FILE` to the group builder when the FASTAs and accessions are in a table, as for PacBio.

Use the ONT outputs to build the model inputs:

```bash
export RUN_INDEX="$BENCHMARK_WORKSPACE/core_run_index.tsv"
export ASSET_MANIFEST="$BENCHMARK_WORKSPACE/ont_embedding/embedding_asset_manifest.tsv"
python shared/rebuild_core_run_index.py --embedding-root "$OUT_ROOT" --output "$RUN_INDEX"
python evo2_abmil/reference_source/environment_attention_optuna/workflow.py build-assets --run-index "$RUN_INDEX" --output "$ASSET_MANIFEST"
```

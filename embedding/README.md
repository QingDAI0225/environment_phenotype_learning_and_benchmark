# Evo2 read embeddings

Run Evo2 7B on the forward fragments and extract layer `blocks.20.mlp.l3`. From the repository root, prepare the ONT inputs with

```bash
python embedding/build_embedding_groups.py --sampled-fasta-dir "$BENCHMARK_WORKSPACE/ont_forward" --fasta-suffix .fragments.fasta --out-dir "$BENCHMARK_WORKSPACE/ont_embedding"
```

Set `EVO2_CONTAINER` to the Evo2 image. Submit one task per group from the repository root. The array writes one directory per sequencing run under `OUT_ROOT`.

```bash
export EMBEDDING_ROOT="$BENCHMARK_WORKSPACE/ont_embedding"
export GROUP_INDEX="$EMBEDDING_ROOT/group_index.tsv"
export OUT_ROOT="$EMBEDDING_ROOT/blocks20_mlp_l3/frag4000_evo2_l20/output_batch32"
mkdir -p logs
sbatch --array="1-$(($(wc -l < "$GROUP_INDEX") - 1))" scheduler/site_examples/embedding/run_embedding_array.sh
```

The array reuses a completed run when its FASTA content, Evo2 model and layer match. Use a new `OUT_ROOT` when changing inputs or model settings.

Pass `--input-manifest FILE` to the group builder when the FASTAs and accessions are in a table, as for PacBio.

Use the ONT outputs to build the model inputs:

```bash
export RUN_INDEX="$BENCHMARK_WORKSPACE/core_run_index.tsv"
export ASSET_MANIFEST="$BENCHMARK_WORKSPACE/ont_embedding/embedding_asset_manifest.tsv"
python shared/rebuild_core_run_index.py --embedding-root "$OUT_ROOT" --output "$RUN_INDEX"
python evo2_abmil/reference_source/environment_attention_optuna/workflow.py build-assets --run-index "$RUN_INDEX" --output "$ASSET_MANIFEST"
```

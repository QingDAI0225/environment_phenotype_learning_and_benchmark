# Evo2 ABMIL

Train Evo2 ABMIL on the read embeddings using the six [ONT BioProject splits](../metadata/core_project_nested_splits.tsv). Build the read embedding manifest with `reference_source/environment_attention_optuna/workflow.py build-assets --run-index INDEX --output MANIFEST`. Pass `--asset-manifest MANIFEST --run-index INDEX --align-main` to the matched-depth training script.

| Analysis | How to run it |
| --- | --- |
| Full-depth ensemble (2,000 reads) | [Fit the six ONT folds and prepare the ten-seed ensemble](seed_ensemble/README.md). These folds also supply the full-depth mean-pooling control for reduced test depth. |
| Depth-matched training at 2,000 reads | Fit the six folds with the Slurm command below. |
| Depth-matched training below 2,000 reads | Submit `sbatch --array=1-540 scheduler/site_examples/evo2_abmil/embedding_depth_retrain/run_matched_9depth.slurm`. The array covers nine depths, six folds and ten training subsets. The [ONT evaluation](../evaluation/README.md) pools the held-out predictions. |
| Ten-seed ensembles at reduced depths | The depth-matched training array fits seeds 1–3 for each configuration. Submit the [ensemble array](../scheduler/site_examples/evo2_abmil/embedding_depth_retrain/extend_matched_ensemble.slurm) for tasks 1–540 to fit seeds 4–10, then submit [the ten-seed summary job](../scheduler/site_examples/evo2_abmil/embedding_depth_retrain/aggregate_matched_10seed.slurm). For the 2,000-read models, see [full-depth ensembles](seed_ensemble/README.md). |
| Mean-pooling and TNF comparisons | Use the selected ABMIL configurations at the corresponding depth and training repeat. Run the control arrays below after the ABMIL fits finish. |

For the six full-depth fits, activate the Evo2 ABMIL environment and use the `RUN_INDEX` and `ASSET_MANIFEST` from the [embedding step](../embedding/README.md).

```bash
analyses="$BENCHMARK_WORKSPACE/embedding_results/method_benchmark_data_20260503/analyses"
jobs=scheduler/site_examples/evo2_abmil/embedding_depth_retrain
mkdir -p slurm_logs
ENV_PATH="$CONDA_PREFIX" DEPTH_LIST=2000 SUBSET_MANIFEST="$analyses/ont_read_subsets/subsets_2000.tsv" \
  OUT_DIR="$analyses/ont_evo2_depth/units" sbatch --array=1-6 "$jobs/run_array.slurm"
```

For the controls, compute TNF once per BioSample. Each array then fits one control at all ten depths and scores its held-out samples.

```bash
for i in $(seq 1 150); do
  python evo2_abmil/embedding_depth_retrain/precompute_tnf_sample.py --task-id "$i" \
    --metadata metadata/core_samples.tsv --fasta-dir "$BENCHMARK_WORKSPACE/ont_fastas" \
    --out-dir "$analyses/tnf_abmil_matched_ablation_v1" || exit 1
done
for method in mean_pooling tnf_abmil; do
  job=$(ABLATION_METHOD="$method" sbatch --parsable --array=1-546 "$jobs/run_ablation_matched.slurm") || exit 1
  ABLATION_METHOD="$method" sbatch --dependency="afterok:${job%%;*}" "$jobs/aggregate_ablation_matched.slurm" || exit 1
done
```

To run a single depth-matched fit, select its read depth, outer fold and training repeat. This example fits the five-read model for fold 1 and repeat 1 on a GPU.

```bash
analyses="$BENCHMARK_WORKSPACE/embedding_results/method_benchmark_data_20260503/analyses"
python evo2_abmil/embedding_depth_retrain/run_matched.py \
  --run-index "$RUN_INDEX" --asset-manifest "$ASSET_MANIFEST" \
  --subset-manifest "$analyses/ont_read_subsets/subsets_nine.tsv" \
  --out-dir "$analyses/ont_evo2_depth/matched_10_train" \
  --depth 5 --outer-fold 1 --train-replicate 1 --align-main --device cuda
```

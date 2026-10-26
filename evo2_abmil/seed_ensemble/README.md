# Evo2 ABMIL seed ensembles

**Input:** full-depth Evo2 embeddings, fixed BioProject split, selected ABMIL configuration and ordered model seeds.

**Output:** seed-4–10 refits, held-out predictions for ensembles of one through ten seeds, and the ensemble-size curve.

**Run:** `prepare.py --embedding-run-root RUN_ROOT --out-dir OUT_DIR` creates refit and saturation task manifests. Set `METHOD_BENCHMARK_EXPORT_ROOT` to this repository's `evo2_abmil/` directory, `TASK_MANIFEST` to the generated task file and `ENV_PATH` to the Evo2 ABMIL environment. Submit `scheduler/site_examples/refit_array.slurm`, then `scheduler/site_examples/saturation_array.slurm`, and run `aggregate.py` after all tasks finish. The seed order, split and 2,000-read subset are fixed by the task manifests.

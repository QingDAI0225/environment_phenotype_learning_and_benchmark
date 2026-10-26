# Within-taxon environment prediction

Nine bacterial groups use **direct Kraken2 assignments to the focal taxid**: two families, four genera and three species. Reads assigned to descendants do not enter the focal pool. Groups are selected by nested BioProject-plan feasibility, using the rules in Methods 4.5 and Supplementary Methods S7.

## Render the manuscript figure

Use the plotting environment in `locks/`:

```bash
python reproduce.py within-taxon
```

The figure and source tables are under `manuscript_outputs/within_taxon/`; manuscript copies are under `manuscript_outputs/figures/` and `manuscript_outputs/tables/`. Panel A uses circles for all groups. Panels B and C use 5,000 accepted joint project-label maps for Evo2 and TNF, respectively. All final fits passed convergence checks; `CONVERGENCE_AUDIT.json` records the checks and numerical retries.

## Reproduce discovery and model fitting

Set `BENCHMARK_WORKSPACE` to the external asset directory in `EXTERNAL_ASSETS.tsv`. The `method_benchmark_ml_v2` environment (`locks/taxonomy_ml_conda_explicit.txt`) is required for discovery, feature preparation and fitting. Use one BLAS thread per process.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python within_taxon/discover.py
python within_taxon/run.py prepare
python within_taxon/run.py maps --workers 32
python within_taxon/run.py fit --permutation 0 --representation evo2
python within_taxon/run.py fit --permutation 0 --representation tnf
```

Fit permutations 1–5,000 separately for each representation with the same `fit` command. Scheduler examples are in `scheduler/site_examples/within_taxon/`. Fitting uses Sapphire Rapids CPUs and the numerical environment specified in the benchmark locks.

`WITHIN_TAXON_WORK` optionally selects the work directory; it defaults to `embedding_results/method_benchmark_data_20260503/analyses/within_exact_taxid_project_nested` under the asset workspace. Completed units are reused. `WITHIN_TAXON_FIT_ROOT` can select a separate fitted-unit output directory. After fitting, `python within_taxon/report.py` audits units and aggregates results. `--plot-only` redraws the packaged tables without fitting. `WITHIN_TAXON_REPORT` can select another report directory.

To aggregate the completed external fits directly, set `WITHIN_TAXON_WORK` to `embedding_results/method_benchmark_data_20260503/analyses/within_exact_taxid_9_project_nested_converged_v1` under the asset workspace.

The L-BFGS ceiling is 20,000 iterations. On a convergence warning, the identical standardized values are recast to float64 and the optimization is repeated with the same C and tolerance. Reports require zero final convergence warnings. This optimization rule applies to observed and permuted plans, and no accepted label map is dropped because of an optimizer failure.

## Inputs and inference

- `inputs/groups.tsv`: taxids, exact candidate-pool coverage and observed read budgets.
- `inputs/candidate_read_pool.tsv`: 17,318 unique read identities and feature-row indices.
- `inputs/feature_sources.tsv`: embedding and sequence hashes.
- `inputs/sampling_namespaces.tsv`: frozen namespaces used in deterministic selection hashes.
- `inputs/observed_plan.tsv`: outer and inner read selections under observed labels.
- `inputs/maps.json`: the shared project-label maps; `inputs/maps_audit.json` records feasibility acceptance.
- `NUMERICAL_FUNCTIONS.json`: AST hashes of the planner, probe and canonical TNF functions.

Each project receives one label across all groups, with global project-label counts preserved. Map acceptance uses only nested-plan feasibility. The same planner and eligibility rules apply to observed and permuted labels. Retained environments, selected reads, read budgets and split counts may differ across maps. Every accepted plan is retuned for each representation. The primary statistic averages BA minus 1/K equally across groups; it does not pool all fragments into one score.

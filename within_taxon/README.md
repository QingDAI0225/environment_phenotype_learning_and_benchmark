# Within-taxon environment prediction

The analysis uses direct Kraken2 assignments to nine focal taxids: two families, four genera and three species. Reads assigned to descendants are excluded. Methods 4.6 and Supplementary Methods S2 describe how groups and read budgets were selected.

## Fig. 2. Within-taxon prediction

```mermaid
---
config:
  flowchart:
    rankSpacing: 26
    nodeSpacing: 24
    padding: 9
    wrappingWidth: 240
---
flowchart TB
    groups["ONT fragments grouped by<br/>nine exact Kraken2 taxids"]
    evo["Evo2 embeddings"]
    tnf["4-mer frequencies (TNF)"]
    fit["Logistic regression<br/>within each taxon"]
    out["Balanced accuracy over chance"]
    groups --> evo & tnf
    evo & tnf --> fit --> out
    classDef default fill:#e1eef9,stroke:#3c709b,color:#153754
```

## Plot the within-taxon results

From the repository root, use the [reporting environment](../locks/README.md) to draw Fig. 2 and export the supplementary tables from the [published results](../results/within_taxon/).

```bash
python reproduce.py within-taxon
python within_taxon/publication.py
```

Panels B and C of Fig. 2 use 5,000 accepted joint project-label maps for Evo2 and TNF. See the [convergence checks](../results/within_taxon/CONVERGENCE_AUDIT.json).

## Reproduce discovery and model fitting

Set `BENCHMARK_WORKSPACE` to the data directory used to prepare the ONT fragments, Kraken2 classifications and Evo2 embeddings. Use the same `ASSET_MANIFEST` as in the [embedding workflow](../embedding/README.md). The `method_benchmark_ml_v2` environment (`locks/taxonomy_ml_conda_explicit.txt`) is required for discovery, feature preparation and fitting. Use one BLAS thread per process.

Discovery obtains taxon lineages from the PlusPFP database or the samples' Kraken2 reports. Set `DB_ROOT` or `KRAKEN2_DB` to the database directory if it is outside the workspace.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python within_taxon/discover.py
python within_taxon/run.py prepare
python within_taxon/run.py maps --workers 32
python within_taxon/run.py fit --permutation 0 --representation evo2
python within_taxon/run.py fit --permutation 0 --representation tnf
```

Fit permutations 1–5,000 for each representation. From the repository root in the same ML environment, submit the Slurm array. Each task fits ten permutations for one representation using the same verified feature matrix. If you change the read inputs or project labels, rerun preparation, map generation and fitting. A fit can be reused when its feature matrix, analysis protocol and BioProject labels match.

```bash
REPO_ROOT="$PWD" WITHIN_TAXON_PYTHON="$(command -v python)" \
  sbatch scheduler/site_examples/within_taxon/fit.slurm
```

After the array finishes, summarize the fits, draw Fig. 2 and export the supplementary tables. All three commands use the same report directory.

```bash
export WITHIN_TAXON_REPORT="$BENCHMARK_WORKSPACE/within_taxon_report"
python within_taxon/report.py
python reproduce.py within-taxon
python within_taxon/publication.py --output-dir "$WITHIN_TAXON_REPORT/tables"
```

The work directory defaults to `embedding_results/method_benchmark_data_20260503/analyses/within_exact_taxid_project_nested` under the data workspace. To choose a different work or fit directory, set `WITHIN_TAXON_WORK` or `WITHIN_TAXON_FIT_ROOT` before preparing and fitting the models.

Observed and permuted fits use the same L-BFGS settings, with a limit of 20,000 iterations. A convergence warning triggers a fit in double precision with the same standardized features, regularization strength and tolerance. The summary requires convergence for every fit.

## Inputs and inference

- `inputs/groups.tsv`: taxids, exact candidate-pool coverage and observed read budgets.
- `inputs/candidate_read_pool.tsv`: 17,318 unique read identities and feature-row indices.
- `inputs/feature_sources.tsv`: embedding and sequence hashes.
- `inputs/sampling_namespaces.tsv`: frozen namespaces used in deterministic selection hashes.
- `inputs/observed_plan.tsv`: outer and inner read selections under observed labels.
- `inputs/maps.json`: the shared project-label maps; `inputs/maps_audit.json` records feasibility acceptance.

Each project receives one label across all groups, with global project-label counts preserved. Map acceptance uses only nested-plan feasibility. The same planner and eligibility rules apply to observed and permuted labels. Retained environments, selected reads, read budgets and split counts may differ across maps. Every accepted plan is retuned for each representation. The primary statistic is the mean of balanced accuracy minus 1/K across taxa, giving each taxon equal weight.

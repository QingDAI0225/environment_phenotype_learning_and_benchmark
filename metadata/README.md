# ONT samples and BioProject splits

Each environment has six groups of five BioSamples. In outer fold 1, Group 1 from each environment is held out. Folds 2–6 follow the same rule. The five remaining groups rotate through the inner validation folds. Each source BioProject stays in one group.

| Table | Contents |
| --- | --- |
| [Group membership](core_groups.tsv) | Source BioProjects and sample count for each group |
| [Sample accessions](core_samples_publication.tsv) | Environment, group, BioProject, BioSample and sequencing run |
| [Nested splits](core_project_nested_splits.tsv) | Training, validation and test assignments for each BioSample |
| [Model inputs](core_samples.tsv) and [run index](core_run_index_subset.tsv) | Sample metadata and paths to the read embeddings |

In model inputs and predictions, `benchmark_project_id` includes the environment, for example `Marine / Group 1`. The NCBI accession is in `source_bioproject_accession`.

The [benchmark design](benchmark_design.json) lists the read depths, training repeats and model seeds.

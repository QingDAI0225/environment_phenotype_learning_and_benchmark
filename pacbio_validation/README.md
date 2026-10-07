# PacBio external validation

This folder contains the code and compact records for the independent PacBio panel reported in the manuscript. The sampled source selection has 148 BioSamples. Specimen review defines the formal 131-sample evaluation: 47 canonical and 84 challenging BioSamples from 85 source BioProjects. The source selection and evaluation-group tables are both retained so every exclusion and reassignment is traceable.

| Location | Input | Output |
| --- | --- | --- |
| `data/panel_20_per_environment/` | Reviewed public accessions | Frozen source selection, quotas and deterministic seed |
| `scripts/sample_fastq_fragments.py` | Qualifying PacBio FASTQ reads | 2,000 sampled 4-kb fragments per BioSample |
| `external_test/prepare.py` | Selected FASTAs and source metadata | Hashed external-test input manifest |
| `external_test/kraken2_array.slurm` | Sampled FASTAs and full PlusPFP reference | Per-read classification and rank reports |
| `external_test/embed_array.slurm` | Sampled FASTAs and official Evo2 7B Light installation | Frozen layer-20 embeddings |
| `external_test/infer_*.py`, `aggregate_method.slurm` | Frozen ONT-trained models and PacBio features | Member and ensemble probabilities |
| `external_test/summarize.py`, `project_table.py` | Ensemble probabilities and evaluation groups | Overall and BioProject-level tables |
| `external_test/test_time_saturation/` | Fixed 2,000-fragment predictions and positional read subsets | Nine lower-depth curves and 2,000-fragment endpoint |

The six selected core ONT configurations per method are refitted using only the 150 core ONT BioSamples. PacBio labels are used only for scoring. Canonical macro F1 averages the four represented true classes while retaining all five prediction classes. The complete and challenging groups use five-class macro F1. K-means LDA reports the mean score across nine separately evaluated protocol models.

`external_test/INPUTS.json`, `RUN_CONDITIONS.json`, `SCRIPTS_SHA256.tsv`, and `DEPENDENCIES_SHA256.tsv` bind the run to its input assets, software and source. The large FASTAs, embeddings, Kraken2 reference, classifications and neural checkpoints are external assets identified by those records. The frozen test-depth positions are included as `external_test/test_time_saturation/subset_indices.npz`.

`RESULT_SHA256.tsv` lists the checksums and sizes of the packaged panel selection, prediction tables, completion records and figures.

Run each `.slurm` stage from a Slurm login node with the input paths set in `external_test/INPUTS.json`. The workflow uses Kraken2 2.17.1 with full PlusPFP and the official Evo2 7B Light installation, without Transformer Engine. Logs are written under `slurm_logs/`.

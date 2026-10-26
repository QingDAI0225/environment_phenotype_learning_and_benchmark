# Raw read preparation

**Input:** selected SRA runs and the core sample/run manifest.

**Output:** 4-kb forward-read FASTAs organized by BioSample, with source and fragment verification records.

**Run:** set `SELECTED_RUNS` and `OUT_DIR`, then submit `scheduler/site_examples/materialize_and_sample_array.slurm` as an array over the selected runs. `scheduler/site_examples/verify_core150_raw_sra_array.slurm` checks the SRA sources and generated fragments. `organize_by_biosample.py` groups the reads for downstream analysis. The sampling script and frozen read manifest specify the read IDs used by the models.

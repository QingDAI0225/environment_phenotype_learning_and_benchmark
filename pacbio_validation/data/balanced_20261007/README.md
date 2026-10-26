# Balanced PacBio BioSample subset

Seed: `20261007`. Eligible input: `processing_status.tsv` rows marked `ready`.

Balance is within each panel across its supported environments: canonical gut, marine, soil and wastewater have 4 BioSamples each; challenging freshwater, gut, marine, soil and wastewater have 5 each. Canonical freshwater is unavailable.

Within each panel/environment, rank BioProjects by SHA-256 of the seed, panel, environment and project ID. Rank BioSamples similarly, take one per project before taking a second from any project, and continue round-robin until the target is met. This maximizes distinct BioProjects within each cell and makes ties reproducible. No external labels or model performance were used to choose samples.

`full_ready_biosamples.tsv` lists the 304 eligible BioSamples; `full_ready_summary.tsv` summarizes their counts.

`selected_biosamples.tsv` lists the 41-sample equal-environment subset; `summary.tsv` gives its counts, and `allocation.tsv` records the source rows.

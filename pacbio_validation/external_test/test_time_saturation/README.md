# PacBio fixed-model test-depth evaluation

`prepare.py` freezes ten read-index subsets at each lower depth (5, 10, 20, 50, 100, 300, 500, 1,000 and 1,500) using fixed seed 1729, BioSample accession, depth and replicate number. Every method receives the same indices. The 2,000-fragment condition is evaluated once from the full external-test predictions.

Run `prepare.slurm`, then `taxonomy_members.slurm`, `evo2_members.slurm`, `gmm_members.slurm` and `kmeans_members.slurm` for their respective saved ONT-trained models. `verify_read_alignment.slurm` audits the cross-method indices. `aggregate.slurm` checks endpoint parity and writes `summary.tsv`, `metrics.tsv`, `predictions.tsv` and the PDF/PNG curve. The compact frozen index file, audit JSON, summary and figure are included here; large per-read taxonomy counts remain in the asset archive identified by `../INPUTS.json`.

The canonical curve averages macro F1 over its four observed true classes while retaining all five model output classes. All and challenging use five classes. No model or preprocessing transform is refitted at test time.

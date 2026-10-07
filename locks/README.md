# Software environment locks

**Input:** the six explicit Conda package lists in this directory.

**Output:** local environments for taxonomy classical/ABMIL, Evo2 ABMIL, GMM, K-means XGB and K-means LDA. Run, for example, `conda create --prefix /path/to/env --file locks/taxonomy_ml_conda_explicit.txt` from the package root. Use the lock matching the method; `BENCHMARK_INPUTS.json` records additional GPU and reference requirements. These files are inputs, not generated results.

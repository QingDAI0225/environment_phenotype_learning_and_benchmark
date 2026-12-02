# Software environments

To draw the figures or score the published predictions, create the reporting environment and run from the repository root.

```bash
conda create -n metagenome-report -c conda-forge python=3.12 numpy=2.5.3 matplotlib-base=3.11.1 scikit-learn=1.9.0
conda activate metagenome-report
python reproduce.py figures --output-dir ../paper_figures
```

For model training, install the Linux lock for the method. For example, run `conda create -n evo2-abmil --file locks/evo2_abmil_conda_explicit.txt` for Evo2 ABMIL. Evo2 read embedding runs on a GPU using the [embedding instructions](../embedding/README.md).

For the ONT depth experiments, set `ENV_PATH` to the method environment’s installation directory. Jobs that call the environment resolver also accept an active conda environment. If installation is needed, the resolver creates the environment under `$BENCHMARK_WORKSPACE/conda_envs`. The GMM matched-depth job uses the active Python interpreter unless you set `GMM_PYTHON`.

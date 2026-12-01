# Figures

Use `python reproduce.py figures` from the repository root to redraw Figs. 1–4. It writes the PNG, PDF and SVG files to `paper_figures/` next to the repository. Use `--output-dir PATH` to choose a different destination.

For Supplementary Fig. S1, run `python figures/plot_core_oof_confusion.py --output-prefix ../paper_figures/core_oof_confusion`. For Supplementary Fig. S2, run `python figures/plot_classification_coverage.py`.

For example, write the four main figures to a directory you choose.

```bash
python reproduce.py figures --output-dir ../paper_figures
```

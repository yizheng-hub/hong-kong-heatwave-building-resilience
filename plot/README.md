# Study figures

Run "python -B src/run_pipeline.py --figures" from the repository root. Matplotlib draws Figs. 3, 6, 7 and 8 and Figs. S8, S10, S15 and S25 using published tables. Output is written under output/figures/beri/ as PNG and PDF. The remaining illustrations require the original artwork or local inputs. See the [analysis guide](../docs/ANALYSIS.md) for individual scripts.

## Earlier 23-figure notebook

`plot.ipynb` contains 23 executable plotting cells in publication order: Figure 1 through Figure 6, followed by Supplementary Figure S1 through Supplementary Figure S17. Each cell contains its own imports, file reads, calculations and styling. It does not delegate figure construction to an external plotting script.

Running the notebook from either the repository root or this directory writes PNG files to `output/figures/`. The supported automated entry point is `python src/run_pipeline.py --legacy`.

# Reproducing the three experiments

Run `sh code/reproduce.sh` from the repository root to check the saved distances, recompute the crossing indices and redraw the six figures. The [setup instructions](../README.md) list the required packages and tools. When a local copy of `main.tex` is present, the scripts also check the numbers against its tables. If both `main.tex` and `bibtex.bib` are present, the last step builds the paper with pdfLaTeX and BibTeX.

Use `sh code/reproduce.sh --rerun` to simulate all batches again in a temporary directory, including the independent two-dimensional repeat. Set `WORKERS` to limit concurrent processes. The rerun compares every distance to the saved values before replacing the figures. The coupled and product experiments use `flight.cpp` and `flights.cpp`, respectively. The latter implements scalar flights for `product_kernel.py`.

## Distance estimates

All six figures use `estimator.py`. In each block, partition the samples and target into 256 equal-mass cells and minimize the average squared distance between matched centroids. Use one joint 32 by 8 partition in the coupled case and one ordered 256-cell partition per scalar factor in the product cases. The scalar rank matching is the one-dimensional solution of the same assignment problem. The audit compares both solvers on a scalar test.

For UMLA, use the same observation times across coordinates and average the squared costs over 64 stratified schedules. For MLA, there is no random schedule. Add the block costs and take a square root within each batch. Each estimate uses 16,384 samples per block and schedule. Both methods use ordinary Monte Carlo in the coupled models and randomized Sobol transitions for the scalar factors. The plotted lines are pointwise means over four batches, with the full range shaded. There is no averaging over iteration indices.

At population level the resulting quantity equals the distance for MLA and bounds it from above for UMLA. The finite-sample centroid estimates carry sampling and discretization errors. The reported counts compare outer iterations through the recorded horizon. The cost of each outer iteration can differ between methods.

## Data

- `iteration_curves.py` saves the coupled runs in `data/batches` and `data/iterations.csv`. The independent UMLA repeat in `data/repeat.npz` uses a seed offset of 2,000,000.
- `product_curves.py` saves the per-block mean squared costs in `data/product_costs.npz`. An archive key gives the case, batch, coordinate, and MLA step size, with zero identifying UMLA. The axes are iteration and metric, intrinsic before Euclidean. The identity metric stores one column because the distances coincide. Newton and box runs reuse a common standardized scalar law with the coordinate scale factors already summed.
- `data/product.csv` contains the high-dimensional distances at the fixed step sizes selected in the preliminary runs. `python3 -B code/product_curves.py --combine` regenerates the CSV from the saved costs.
- `audit.py` and `product_report.py` validate the saved data and optionally compare it with the LaTeX tables. `intrinsic_report.py` and `product_report.py` render the figures.

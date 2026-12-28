# Reproducing the four experiments

Run `sh code/reproduce.sh` from the repository root to check the saved distances, recompute the crossing indices and redraw the eight figures. The [setup instructions](../README.md) list the required packages and tools. When a local copy of `main.tex` is present, the scripts also check the numbers against its tables. If both `main.tex` and `bibtex.bib` are present, the last step builds the paper with pdfLaTeX and BibTeX.

Use `sh code/reproduce.sh --rerun` to simulate all batches again in a temporary directory, including the independent two-dimensional repeat. Set `WORKERS` to limit concurrent processes. The rerun compares every distance to the saved values before replacing the figures. The coupled and product experiments use `flight.cpp` and `flights.cpp`, respectively. The latter implements scalar flights for `product_kernel.py`.

## Coupled targets in two dimensions

The slow coordinate has squared scale `r1_sq` equal to 16, 32, 64 or 128. The fast coordinate has scale 1. The relative curvature bounds in the paper give $M=13/8$ and $m=3/(8r_1^2)$, so the figures and the printed report use $\kappa=M/m=13r_1^2/3$.

| $r_1^2$ | $\kappa$ | MLA steps |
| ---: | ---: | ---: |
| 16 | 208/3 | 160 |
| 32 | 416/3 | 320 |
| 64 | 832/3 | 640 |
| 128 | 1664/3 | 1280 |

The UMLA clock uses $r=r_1$ and the mesh width is $\delta=0.65/\sqrt{r_1}$. The saved CSV and batch JSON files use the original field name `kappa` for $r_1^2$. New simulations write `r1_sq`. The reader accepts both formats. Batch filenames, random seeds and repeat identifiers use the same integer scales throughout.

Run `python3 -B code/intrinsic_report.py` from the repository root to redraw just these two figures from the saved curves.

## Distance estimates

The six figures for the two-dimensional coupled and 100-dimensional product models use `estimator.py`. In each block, partition the samples and target into 256 equal-mass cells and minimize the average squared distance between matched centroids. Use one joint 32 by 8 partition in the coupled cases and one ordered 256-cell partition per scalar factor in the product cases. The scalar rank matching is the one-dimensional solution of the same assignment problem. The audit compares both solvers on a scalar test.

For these models, UMLA uses the same observation times across coordinates and averages squared costs over 64 stratified schedules. For MLA, there is no random schedule. Add the block costs and take a square root within each batch. Each estimate uses 16,384 samples per block and schedule. Both methods use ordinary Monte Carlo in the coupled models and randomized Sobol transitions for the scalar factors. The plotted lines are pointwise means over four batches, with the full range shaded.

At population level the resulting quantity equals the distance for MLA and bounds it from above for UMLA. The finite-sample centroid estimates carry sampling and discretization errors. The reported counts compare outer iterations through the recorded horizon.

## Bayesian logistic regression in 30 dimensions

`breast_cancer.py` uses all 569 labeled observations in `data/wdbc.data`, the [UCI Wisconsin Diagnostic Breast Cancer data](https://doi.org/10.24432/C5DW2B) (CC BY 4.0). All 30 covariates are standardized. At the posterior mode, form the intrinsic local covariance `C_q = G^(1/2) H_f^(-1) G^(1/2)` and diagonalize it as `V Λ V^T`. Both methods start at `q = q_star + V Λ^(1/2) u`, with independent uniform offsets on [-1.6, -1]. This scales the initial displacement in each principal direction by its local standard deviation.

The joint engine `flight_nd.cpp` follows the simplex faces in the intrinsic chart. It retains only current simplex vertices, updates a single covariate column at a newly visited vertex and checks energy conservation and reversibility. Coordinate lattice spacing is 0.06 times the local marginal standard deviation. The experiment uses four batches of 512 particles, 720 MLA steps with step size 0.4, and 12 UMLA trajectories with r=6 and h=2. Observation times are drawn independently for each UMLA particle.

The reference is obtained by adjusted HMC in logit coordinates, using 24 chains, 500 warmup iterations and 1,500 retained draws per chain. Twelve chains provide reference quantiles; the other twelve provide held-out resamples. Optimal assignment between 20 pairs of 512-particle reference resamples from the two chain groups gives median empirical joint distances 30.17 (intrinsic) and 2.703 (Euclidean). The product decomposition is unavailable for this coupled posterior and the joint empirical estimates have substantial finite-sample error. Report the square root of the average, over four orthonormal bases, of the sum of thirty squared projected one-dimensional transport estimates. The population quantity is bounded above by the corresponding joint Wasserstein distance.

For each of 64 held-out resampling repetitions, compute the mean of four projected estimates from 512-particle reference resamples. The tolerances are the 90th percentiles of these means. The figures show the batch means and ranges, with a shaded calibration band between the 10th and 90th percentiles of the reference means. Crossings use the first iteration after which the batch mean is below the tolerance through the recorded horizon.

The saved intrinsic and Euclidean tolerances are approximately 2.8943 and 0.2402. The crossing iterations are 478 and 463 for MLA, and 4 and 4 for UMLA.

Run `python3 code/breast_cancer.py --run` to regenerate `data/breast_cancer.npz` and the two figures. Omit `--run` to redraw and check the saved results.

## Data

- `iteration_curves.py` saves the coupled runs in `data/batches` and `data/iterations.csv`. The independent UMLA repeat in `data/repeat.npz` uses a seed offset of 2,000,000.
- `product_curves.py` saves the per-block mean squared costs in `data/product_costs.npz`. An archive key gives the case, batch, coordinate, and MLA step size, with zero identifying UMLA. The axes are iteration and metric, intrinsic before Euclidean. The identity metric stores one column because the distances coincide. Newton and box runs reuse a common standardized scalar law with the coordinate scale factors already summed.
- `data/product.csv` contains the high-dimensional distances at the fixed step sizes selected in the preliminary runs. `python3 -B code/product_curves.py --combine` regenerates the CSV from the saved costs.
- `data/breast_cancer.npz` contains the four batches of projected transport estimates, reference calibration and numerical flight diagnostics.
- `audit.py` and `product_report.py` validate the saved data and optionally compare it with the LaTeX tables. `intrinsic_report.py` and `product_report.py` render the figures.

# Underdamped Mirror Langevin Algorithms

This repository contains the numerical experiments comparing the mirror Langevin algorithm (MLA) with the underdamped mirror Langevin algorithm (UMLA). The experiments track intrinsic and Euclidean transport estimates against outer iterations for four settings.

- Coupled Gaussian, Beta and binary entropy targets in two dimensions
- An ill-conditioned Gaussian in 100 dimensions, with the identity and Newton metrics
- Uniform sampling on a 100-dimensional box with a logarithmic barrier
- Bayesian logistic regression on the UCI Wisconsin Diagnostic Breast Cancer data, retaining all 30 standardized features and using curvature-aligned initialization and projected transport estimates

## Reproduce the results

Use Python 3.9–3.12 and a C++14 compiler on macOS or Linux. Run the following commands from the repository root.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r code/requirements.txt
sh code/reproduce.sh
```

The default run checks the saved experiment data, prints the iteration counts and generates eight PDF plots in `figures/`. It works without the manuscript or a LaTeX installation.

To rerun the simulations and compare them with the saved data, use `sh code/reproduce.sh --rerun`. Set `WORKERS` to control the number of worker processes or threads.

See [the experiment notes](code/README.md) for the estimator, data files and validation procedure.

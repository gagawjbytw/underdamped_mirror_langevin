#!/bin/sh
# sh code/reproduce.sh           Validate the saved batches and redraw the figures.
# sh code/reproduce.sh --rerun   Regenerate all four experiments and the replicate.
set -eu
cd "$(dirname "$0")/.."
root=$PWD
tmp=$(mktemp -d "${TMPDIR:-/tmp}/kinetic-figures.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$tmp/matplotlib"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p "$tmp/code/data"
if [ -f main.tex ]; then cp main.tex "$tmp/"; fi
cp code/*.py code/flight.cpp code/flights.cpp code/flight_nd.cpp "$tmp/code/"
cp code/data/repeat.npz code/data/wdbc.data "$tmp/code/data/"
case "${1:-}" in
    --rerun)
        python3 "$tmp/code/iteration_curves.py"
        python3 "$tmp/code/product_curves.py"
        python3 "$tmp/code/breast_cancer.py" --run
        python3 - code/data "$tmp/code/data" <<'PY'
import csv, sys
from pathlib import Path
import numpy as np
def read(folder, name):
    with (Path(folder)/name).open() as f:
        rows = list(csv.reader(f))[1:]
    return [r[:5] for r in rows], np.array([r[5:] for r in rows], dtype=float)
for name in ("iterations.csv", "product.csv"):
    keys, values = read(sys.argv[1], name)
    other_keys, other_values = read(sys.argv[2], name)
    np.testing.assert_array_equal(keys, other_keys)
    np.testing.assert_allclose(values, other_values, rtol=1e-9, atol=1e-10)
    print("PASS regenerated batch distances agree with", name)
with np.load(Path(sys.argv[1])/"breast_cancer.npz") as a, np.load(Path(sys.argv[2])/"breast_cancer.npz") as b:
    for name in a.files:
        np.testing.assert_allclose(a[name], b[name], rtol=1e-7, atol=1e-9)
    print("PASS regenerated breast cancer experiment agrees with the saved curves")
PY
        ;;
    "") cp code/data/iterations.csv code/data/product.csv code/data/product_costs.npz code/data/breast_cancer.npz "$tmp/code/data/"
        ln -s "$root/code/data/batches" "$tmp/code/data/batches"
        python3 "$tmp/code/breast_cancer.py" ;;
    *) echo "Usage: sh code/reproduce.sh [--rerun]" >&2; exit 2 ;;
esac
python3 "$tmp/code/intrinsic_report.py"
python3 "$tmp/code/audit.py" "$@"
python3 "$tmp/code/product_report.py"
mkdir -p figures
cp "$tmp"/figures/iterations_*.pdf figures/
if [ -f main.tex ] && [ -f bibtex.bib ]; then
    sh code/build.sh
fi

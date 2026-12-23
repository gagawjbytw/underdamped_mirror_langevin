"""Simulate the 96 MLA and UMLA batches and aggregate distances by iteration."""
import csv, json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from intrinsic import LEVELS, METHODS, REPS, simulate

FAMILIES = {"normal": "Gaussian", "beta": "Beta", "binary": "Binary entropy"}
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "code" / "data"
CURVES = DATA / "iterations.csv"


def generate():
    (DATA/"batches").mkdir(parents=True, exist_ok=True)
    keys = [(name, k, m) for k in reversed(LEVELS) for name in FAMILIES for m in METHODS]
    jobs = [(*key, b) for key in keys for b in range(REPS)]
    tmp = CURVES.with_suffix(".csv.tmp")
    with ProcessPoolExecutor(max_workers=int(os.getenv("WORKERS", "6"))) as pool:
        runs = pool.map(simulate, jobs)
        with tmp.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["target", "kappa", "method", "iteration", "metric",
                        *[f"batch_{b+1}" for b in range(REPS)], "mean", "min", "max"])
            for key in keys:
                curves = np.stack([next(runs) for _ in range(REPS)], axis=1)
                for b in range(REPS):
                    dest = DATA/"batches"/("{}-{}-{}-{}.json".format(*key, b))
                    dest.write_text(json.dumps(dict(target=key[0], kappa=key[1], method=key[2],
                        rep=b, distances=curves[:, b, :].tolist()), allow_nan=False)+"\n")
                for j, step in enumerate(curves):
                    for metric, vals in zip(("intrinsic", "euclidean"), step.T):
                        w.writerow([*key, j, metric, *vals, vals.mean(), vals.min(), vals.max()])
                print(*key, len(curves)-1, flush=True)
    tmp.replace(CURVES)


if __name__ == "__main__":
    generate()

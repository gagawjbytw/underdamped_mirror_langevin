"""Check the coupled gradients, full-dimensional flights, and joint distances."""
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import partial
import csv
import os
import sys
import json
import numpy as np
from intrinsic import (NAMES, Coordinate, R1_SQ_VALUES, EPS, EPS_X, Mesh, umla_step,
                       ETA, feature, reference, matching, simulate, REPS, METHODS,
                       EPOCHS, WINDOW_WEIGHT, WINDOW, relative_condition_number)
from estimator import scalar_matching, schedules, N, HISTORIES, CELLS
from iteration_curves import CURVES, FAMILIES, ROOT, DATA, read_r1_sq


def potentials(p, x):
    if p.name == "normal":
        return 0.5 * p.l * x * x, np.ones_like(x)
    if p.name == "gamma":
        return x - (p.a - 1) * np.log(x), p.B / x**2
    if p.name == "beta":
        return -(p.a - 1) * np.log(x * (1 - x)), p.B * (1 / x**2 + 1 / (1 - x) ** 2)
    if p.name == "orthant":
        t = x * p.l
        return t * (np.log(t / 32) - 1), 1 / x
    # Subtract the minimum analytically before differencing large potentials.
    z = 2 * x - 1
    return p.L**2 * (0.5 * np.log1p(-(z**2)) + z * np.arctanh(z)), p.B / (x * (1 - x))


def geometry():
    for name in NAMES:
        for r1_sq in (*R1_SQ_VALUES, 2048):
            for slow in [True, False]:
                p = Coordinate(name, r1_sq, slow)
                u = np.linspace(-3.85, 3.85, 39)
                q = p.r * u
                x = p.x(q)
                f, G = potentials(p, x)
                y, d, g = p.params(x)
                np.testing.assert_allclose(p.q(x), q, atol=2e-11)
                np.testing.assert_allclose(p.inv_z(y), x, atol=1e-11)
                np.testing.assert_allclose(g * p.C, np.sqrt(G), rtol=1e-9)
                err = p.potential(q) - f - 0.5 * np.log(G)
                assert np.ptp(err) < 1.0e-9
                inc = (
                    1e-5 * np.minimum(x, 1 - x)
                    if name in ("beta", "binary")
                    else 1e-5 * np.maximum(abs(x), 1.0e-6) if name != "normal" else 1e-5
                )
                dp = (potentials(p, x + inc)[0] - potentials(p, x - inc)[0]) / (2 * inc)
                np.testing.assert_allclose(d * p.C, dp, rtol=2e-6, atol=5.0e-7)
                np.testing.assert_allclose(
                    (p.q(x + inc) - p.q(x - inc)) / (2 * inc), np.sqrt(G), rtol=2e-7
                )
                b, db = feature(p, x)
                def tilt(z):
                    return -np.log1p(ETA * .83 * feature(p, z)[0])
                num = (tilt(x+inc) - tilt(x-inc))/(2*inc)
                np.testing.assert_allclose(-ETA*.83*db/(1+ETA*.83*b), num,
                                           rtol=3e-6, atol=1e-5)
                h = 2e-5 * p.r
                np.testing.assert_allclose(
                    (p.potential(q - h) - p.potential(q + h)) / (2 * h),
                    p.force(q),
                    rtol=1e-6,
                    atol=1e-7,
                )
                if slow and r1_sq in R1_SQ_VALUES and name in ("normal", "beta", "binary"):
                    dx = float(p.x(0.0) - p.x(-0.9 * p.r))
                    assert 0.6 * dx > EPS_X[name]
    print(
        "PASS 50 profiles with interaction, potential, arclength, derivative, force, MLA coefficients and gap thresholds"
    )


def reverse():
    rng = np.random.default_rng(974325)
    choice = np.random.default_rng(974326)
    total = 0
    for name in FAMILIES:
        for r1_sq in (16,128):
            ps = [Coordinate(name,r1_sq,b) for b in (True,False)]
            for scale in (1., .75, .5):
                mesh = Mesh(ps,.65*r1_sq**(-.25)*scale)
                n = 2048
                q = rng.uniform(-3.,3.,(n,2))*[np.sqrt(r1_sq),1.]
                v = rng.normal(size=(n,2))
                t = rng.uniform(0.,3.,n)
                u,v1,counts=mesh.move(q,v,t)
                assert np.all(counts>=1)
                np.testing.assert_allclose(mesh.energy(q,v),mesh.energy(u,v1),atol=1.e-10,rtol=0)
                w,v2,back=mesh.move(u,-v1,t)
                np.testing.assert_allclose(w,q,atol=1.e-8,rtol=0)
                np.testing.assert_allclose(v2,-v,atol=1.e-8,rtol=0)
                np.testing.assert_array_equal(counts,back)
                mid,vm,c1=mesh.move(q,v,.43*t)
                end,ve,c2=mesh.move(mid,vm,.57*t)
                np.testing.assert_allclose(u,end,atol=1.e-8,rtol=0)
                np.testing.assert_allclose(v1,ve,atol=1.e-8,rtol=0)
                np.testing.assert_array_equal(c1+c2,counts+1)
                total+=n
            end,pieces=umla_step(mesh,q,rng,r1_sq,choice=choice)
            assert np.isfinite(end).all() and np.all(pieces>0)
    print("PASS",total,"joint flights, energy, reversal and segment counts")


def joint():
    for name in FAMILIES:
        for r1_sq in R1_SQ_VALUES:
            for a, b in zip(reference(name, r1_sq), reference(name, r1_sq, 131072)):
                assert matching(a, b) < .002
                assert np.cov(a.T)[0,1] > 0
                # Reflection of one axis preserves both marginals by symmetry.
                reflected = a.copy()
                reflected[:, 1] = 2*a[:, 1].mean() - a[:, 1]
                assert matching(a, reflected) > 1.e-4
    # Confirm that monotone scalar transport solves the same assignment
    # as the joint solver, with no change of normalization.
    rng = np.random.default_rng(548207)
    v = np.sort(rng.normal(size=N))
    ref = np.sort(rng.normal(size=CELLS))
    c = v.reshape(CELLS, -1).mean(axis=1)
    exact = matching(np.column_stack((c, np.zeros_like(c))),
                     np.column_stack((ref, np.zeros_like(ref))))
    np.testing.assert_allclose(scalar_matching(v, ref), exact, rtol=1e-12)
    for r in (1., 10., np.sqrt(128.)):
        times = np.array(list(schedules(115, r, EPOCHS)))
        assert times.shape == (EPOCHS, HISTORIES)
        assert np.all((times > 0) & (times <= 2*np.ceil(1.5*r)))
    print("PASS target quadrature, dependence, scalar assignment and clock schedules")


def crossing(mean, tol):
    """First index strictly below tolerance for the rest of the recorded run."""
    n = 1 + int(np.max(np.flatnonzero(mean >= tol), initial=-1))
    assert n < len(mean), "tolerance not attained"
    return n


def recorded():
    for r1_sq in R1_SQ_VALUES:
        m = Fraction(3, 8 * r1_sq)
        assert relative_condition_number(r1_sq) == Fraction(13, 8) / m
    with CURVES.open() as f:
        rows = list(csv.DictReader(f))
    by = {}
    for row in rows:
        key = row["metric"], row["target"], read_r1_sq(row), row["method"]
        by.setdefault(key, []).append(row)
    assert len(by) == 48
    assert len(list((DATA / "batches").glob("*.json"))) == 96
    crossings = {}
    for (metric, name, r1_sq, method), series in by.items():
        assert name in FAMILIES and r1_sq in R1_SQ_VALUES and method in METHODS
        assert metric in ("intrinsic", "euclidean")
        tol = EPS if metric == "intrinsic" else EPS_X[name]
        n = 10*r1_sq if method == "MLA" else EPOCHS
        assert [int(r["iteration"]) for r in series] == list(range(n+1))
        errors = np.array([[float(r[f"batch_{b}"]) for b in range(1, 5)] for r in series])
        assert np.isfinite(errors).all() and np.all(errors > 0)
        stats = np.array([[float(r[c]) for c in ("mean", "min", "max")] for r in series])
        np.testing.assert_allclose(stats, np.column_stack(
            [errors.mean(axis=1), errors.min(axis=1), errors.max(axis=1)]), rtol=1e-12)
        field = 0 if metric == "intrinsic" else 1
        for b in range(4):
            raw = DATA / "batches" / f"{name}-{r1_sq}-{method}-{b}.json"
            batch = json.loads(raw.read_text())
            assert read_r1_sq(batch) == r1_sq
            assert (batch["target"], batch["method"], batch["rep"]) == (name, method, b)
            a = np.asarray(batch["distances"])
            assert a.shape == (n+1, 2)
            np.testing.assert_allclose(errors[:, b], a[:, field],
                                       rtol=1e-9, atol=1e-10)
        if method == "UMLA":
            other = by[metric, name, r1_sq, "MLA"][0]
            start = [float(other[f"batch_{b}"]) for b in range(1, 5)]
            np.testing.assert_allclose(errors[0], start, atol=5e-11)
        if name == "normal" and metric == "intrinsic":
            other = by["euclidean", name, r1_sq, method]
            np.testing.assert_allclose(stats[:, 0], [float(r["mean"]) for r in other])
        crossings[metric, name, r1_sq, method] = crossing(stats[:, 0], tol)
    print("Coupled targets (MLA / UMLA)")
    for r1_sq in R1_SQ_VALUES:
        for metric in ("intrinsic", "euclidean"):
            counts = []
            for name, title in FAMILIES.items():
                a, b = (crossings[metric, name, r1_sq, method] for method in METHODS)
                counts.append(f"{title} {a} / {b}")
            print(f"r1^2={r1_sq} kappa={relative_condition_number(r1_sq)}", metric, *counts)
    if not (ROOT / "main.tex").is_file():
        print("PASS coupled runs, 96 raw batches, all iterations and paired starts")
        return crossings
    tex = (ROOT / "main.tex").read_text()
    section = tex.split(r"\section{Numerical Experiments}")[1].split(r"\section{Conclusion}")[0]
    metrics = ("intrinsic", "euclidean")
    for metric in metrics:
        path = ROOT / f"figures/iterations_{metric}.pdf"
        assert path.is_file() and str(path.relative_to(ROOT)) in section
    table = section.split(r"\label{tab:cross}")[1].split(r"\end{tabular}")[0]
    entries = [row.split("&") for row in table.splitlines() if row and row[0].isdigit()]
    assert len(entries) == len(R1_SQ_VALUES)
    for r1_sq, row in zip(R1_SQ_VALUES, entries):
        assert int(row[0]) == r1_sq and len(row) == 2 + len(metrics) * len(FAMILIES)
        assert Fraction(row[1].strip(" $")) == relative_condition_number(r1_sq)
        for cell, (metric, name) in zip(row[2:], [(m, f) for m in metrics for f in FAMILIES]):
            counts = [crossings[metric, name, r1_sq, method] for method in METHODS]
            assert [int(v) for v in cell.strip().rstrip("\\").split("/")] == counts
            assert counts[1] in (2, 3)
    assert WINDOW_WEIGHT == 7/8 and WINDOW == (1.5, 2.1)
    for metric, step, names, digits in (("intrinsic", 3, FAMILIES, 3),
                                        ("euclidean", 2, ("beta", "binary"), 4)):
        for name in names:
            val = float(by[metric, name, max(R1_SQ_VALUES), "UMLA"][step]["mean"])
            assert f"{val:.{digits}f}" in section
    print("PASS 24 panels, 48 curves, 96 raw batches, all iterations, paired starts and table entries")
    return crossings


def validation(crossings, rerun=False):
    """Compare every crossing with an independent four-batch replicate."""
    keys = [(name, r1_sq, "UMLA") for r1_sq in reversed(R1_SQ_VALUES) for name in FAMILIES]
    jobs = [(*key, b) for key in keys for b in range(REPS)]
    saved = DATA/"repeat.npz"
    if rerun:
        with ProcessPoolExecutor(max_workers=int(os.getenv("WORKERS", "6"))) as pool:
            runs = pool.map(partial(simulate, seed_offset=2_000_000), jobs)
            fresh = np.stack(list(runs))
        with np.load(saved) as ref:
            np.testing.assert_allclose(fresh, ref["distances"], rtol=1e-9, atol=1e-10)
    with np.load(saved) as ref:
        assert list(ref["jobs"]) == ["-".join(map(str, j)) for j in jobs]
        fresh = ref["distances"]
    assert fresh.shape == (len(jobs), EPOCHS+1, 2)
    assert np.isfinite(fresh).all() and (fresh > 0).all()
    changes = []
    for j, key in enumerate(keys):
        mean = fresh[j*REPS:(j+1)*REPS].mean(axis=0)
        for i, metric in enumerate(("intrinsic", "euclidean")):
            tol = EPS if i == 0 else EPS_X[key[0]]
            previous = crossings[(metric, *key)]
            other = crossing(mean[:, i], tol)
            if previous != other:
                changes.append((key, metric, previous, other))
    print("Independent UMLA batches, changes among 24 crossings:", changes)


if __name__ == "__main__":
    geometry()
    reverse()
    joint()
    validation(recorded(), rerun="--rerun" in sys.argv)

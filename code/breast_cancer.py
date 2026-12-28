"""Joint 30-dimensional WDBC posterior with curvature-aligned initialization."""

import argparse
import ctypes as ct
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
from scipy.spatial.distance import cdist
from scipy.special import expit
from intrinsic import arc, inverse_arc
from estimator import REPS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "data"

DIM = 30
MIRROR = 128.
ALPHA = .4
R = 6.
H = 2.
GRID_WIDTH = .06
GRID_RADIUS = 1500
SEED = 67022100
SAMPLES = 512
MLA_STEPS = 720
UMLA_STEPS = 12
REFERENCE_CHAINS = 24
REFERENCE_WARMUP = 500
REFERENCE_DRAWS = 1500
REFERENCE_RESAMPLES = 64
JOINT_RESAMPLES = 20


def matmul(left, right):
    # Accelerate can report floating-point flags for a finite matrix product.
    # Check the actual result so a genuine nonfinite value still stops the run.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        result = left @ right
    if not np.isfinite(result).all():
        raise ArithmeticError("nonfinite matrix product")
    return result


class Posterior:
    def __init__(self):
        path = DATA / "wdbc.data"
        raw = np.loadtxt(path, delimiter=",", usecols=range(2, 32))
        labels = np.loadtxt(path, delimiter=",", usecols=(1,), dtype=str)
        assert raw.shape == (569, DIM) and set(labels) == {"M", "B"}
        raw = (raw - raw.mean(axis=0)) / raw.std(axis=0)
        self.design = np.ascontiguousarray(raw * np.where(labels == "M", 1, -1)[:, None])

        def objective(x):
            margin = -np.einsum("ij,j->i", self.design, x)
            value = np.logaddexp(0, margin).sum() - 2 * np.log1p(-x * x / 4).sum()
            return value, -np.einsum("ij,i->j", self.design, expit(margin)) + 4 * x / (4 - x * x)

        fit = minimize(objective, np.zeros(DIM), jac=True, method="L-BFGS-B",
                       bounds=[(-1.998, 1.998)] * DIM,
                       options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 3000})
        if not fit.success or np.max(np.abs(fit.jac)) > 1e-4:
            raise ArithmeticError(fit.message)
        self.mode = fit.x
        probability = expit(-np.einsum("ij,j->i", self.design, self.mode))
        metric = self.metric(self.mode)
        hessian = np.einsum("ni,n,nj->ij", self.design,
                            probability * (1 - probability), self.design)
        hessian += np.diag(metric / 64)
        self.covariance = np.linalg.inv(hessian)
        self.centre = self.to_q(self.mode)
        self.scales = np.sqrt(np.diag(self.covariance) * metric)

    @staticmethod
    def metric(x):
        return 256 * (4 + x * x) / (4 - x * x)**2

    @staticmethod
    def to_q(x):
        return np.sqrt(MIRROR) * arc(2 * np.arctanh(x / 2))

    @staticmethod
    def to_x(q):
        return 2 * np.tanh(.5 * inverse_arc(q / np.sqrt(MIRROR)))

    def mla_step(self, x, rng, alpha):
        margin = -matmul(x, self.design.T)
        gradient = -matmul(expit(margin), self.design) + 4 * x / (4 - x * x)
        y = 2 * x / (4 - x * x)
        y += (-alpha * gradient + np.sqrt(2 * alpha * self.metric(x))
              * rng.standard_normal(x.shape)) / MIRROR
        new = 4 * y / (1 + np.hypot(1, 2 * y))
        if not np.isfinite(new).all() or np.any(np.abs(new) >= 2):
            raise ArithmeticError("MLA left its coefficient box")
        return new

    def chart_potential(self, q):
        z = inverse_arc(q / np.sqrt(MIRROR))
        x = 2 * np.tanh(.5 * z)
        log_barrier = -2 * (np.logaddexp(.5 * z, -.5 * z) - np.log(2.))
        margin = -matmul(x, self.design.T)
        return (np.logaddexp(0, margin).sum(axis=1)
                + (-3 * log_barrier + .5 * np.log(16 * (4 + x*x))).sum(axis=1))


def initial_positions(model, count, seed):
    offsets = np.random.default_rng(seed).uniform(-1.6, -1, (count, DIM))
    # The local covariance in the intrinsic chart is
    # G(mode)^(1/2) H_f(mode)^(-1) G(mode)^(1/2).
    # Keep the article's dimensionless offsets, now in its principal axes.
    root_metric = np.sqrt(model.metric(model.mode))
    covariance = model.covariance * np.outer(root_metric, root_metric)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    indices = np.argmax(np.abs(eigenvectors), axis=0)
    eigenvectors *= np.sign(eigenvectors[indices, np.arange(DIM)])
    return model.centre + matmul(offsets * np.sqrt(eigenvalues), eigenvectors.T)


class FlightMesh:
    def __init__(self, model, library, width):
        self.model = model
        self.spacing = np.ascontiguousarray(width * model.scales)
        self.columns = np.ascontiguousarray(model.design.T)
        self.axis = np.arange(-GRID_RADIUS, GRID_RADIUS + 1)
        q = model.centre[:, None] + self.spacing[:, None] * self.axis
        z = inverse_arc(q / np.sqrt(MIRROR))
        self.x = np.ascontiguousarray(2 * np.tanh(.5 * z))
        # Stable even when the primal coordinate is very close to the box wall.
        log_barrier = -2 * (np.logaddexp(.5 * z, -.5 * z) - np.log(2.))
        self.penalty = np.ascontiguousarray(-3 * log_barrier
                                            + .5 * np.log(16 * (4 + self.x**2)))
        self.library = ct.CDLL(str(library))
        self.fly = self.library.fly_batch
        vec = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        ints = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
        self.fly.argtypes = [ct.c_int] * 4 + [vec] * 8 + [ints, vec, ct.POINTER(ct.c_int)]
        self.fly.restype = ct.c_int

    def move(self, q, v, duration):
        q, v, duration = [np.array(a, dtype=np.float64, order="C", copy=True)
                          for a in (q, v, duration)]
        counts = np.zeros(len(q), np.int32)
        errors = np.zeros(len(q))
        failure = ct.c_int(-1)
        status = self.fly(len(q), DIM, len(self.model.design), len(self.axis),
                          self.columns, self.x, self.penalty, self.model.centre,
                          self.spacing, q, v, duration, counts, errors, ct.byref(failure))
        if status:
            raise ArithmeticError(f"flight error {status} in particle {failure.value}; "
                                  f"pieces={counts[failure.value]}")
        if np.max(np.abs(errors), initial=0) > 1e-6:
            raise ArithmeticError(f"flight energy error {np.max(np.abs(errors))}")
        return q, v, counts, np.max(np.abs(errors), initial=0)

    def interpolant(self, q):
        """Independent reconstruction from all simplex vertex values."""
        t = (q - self.model.centre) / self.spacing + GRID_RADIUS
        base = np.floor(t).astype(int)
        fraction = t - base
        order = np.argsort(-fraction)
        vertices = np.repeat(base[None, :], DIM + 1, axis=0)
        for k, coordinate in enumerate(order):
            vertices[k + 1:, coordinate] += 1
        axes = np.arange(DIM)
        x = self.x[axes, vertices]
        penalty = self.penalty[axes, vertices].sum(axis=1)
        margins = -matmul(x, self.model.design.T)
        values = np.logaddexp(0, margins).sum(axis=1) + penalty
        return values[0] + np.dot(np.diff(values), fraction[order])

    def verify(self):
        rng = np.random.default_rng(1231)
        q = self.model.centre + self.model.scales * rng.uniform(-1.6, -1, (8, DIM))
        v = rng.normal(size=q.shape)
        durations = rng.uniform(.1, 2, len(q))
        q1, v1, _, _ = self.move(q, v, durations)
        q2, v2, _, _ = self.move(q1, -v1, durations)
        np.testing.assert_allclose(q2, q, atol=1e-7, rtol=0)
        np.testing.assert_allclose(v2, -v, atol=1e-7, rtol=0)
        before = np.array([self.interpolant(p) for p in q]) + .5 * (v*v).sum(axis=1)
        after = np.array([self.interpolant(p) for p in q1]) + .5 * (v1*v1).sum(axis=1)
        np.testing.assert_allclose(before, after, atol=1e-6, rtol=0)
        print("Flight audit: max energy error", np.max(np.abs(before - after)),
              "max reversal error", np.max(np.abs(q2 - q)), flush=True)


def observation_times(rng, count):
    choices = rng.random(count)
    tau = np.empty(count)
    mask = choices < .875
    tau[mask] = rng.uniform(1.5 * R, 2.1 * R, mask.sum())
    mask = (choices >= .875) & (choices < .9375)
    tau[mask] = rng.uniform(0., 3 * R, mask.sum())
    mask = choices >= .9375
    tau[mask] = H * rng.integers(1, int(np.ceil(3 * R / H)) + 1, mask.sum())
    return tau


def run_chunk(mesh, q, v, tau, innovations):
    q = q.copy()
    v = v.copy()
    pieces = np.zeros(len(q), dtype=np.int64)
    error = 0.
    beta = np.exp(-H / (2 * R))
    for j in range(innovations.shape[0]):
        active = np.flatnonzero(tau > j * H)
        if not len(active):
            break
        duration = np.minimum(H, tau[active] - j * H)
        q[active], momentum, counts, err = mesh.move(q[active], v[active], duration)
        v[active] = beta * momentum + np.sqrt(1 - beta**2) * innovations[j, active]
        pieces[active] += counts
        error = max(error, err)
    return q, pieces, error


def umla_step(mesh, states, rng, worker_pool, workers):
    count = len(states)
    tau = observation_times(rng, count)
    v = rng.standard_normal(states.shape)
    innovations = rng.standard_normal((int(np.ceil(3 * R / H)), *states.shape))
    indices = np.array_split(np.arange(count), min(workers, count))
    jobs = [worker_pool.submit(run_chunk, mesh, states[ix], v[ix], tau[ix], innovations[:, ix])
            for ix in indices]
    results = [job.result() for job in jobs]
    q = np.concatenate([r[0] for r in results])
    pieces = np.concatenate([r[1] for r in results])
    return q, pieces, max(r[2] for r in results)


def split_rhat(chains):
    """Split-chain R-hat for arrays of shape (chain, draw, coordinate)."""
    half = chains.shape[1] // 2
    z = np.concatenate((chains[:, :half], chains[:, -half:]), axis=0)
    within = z.var(axis=1, ddof=1).mean(axis=0)
    between = half * z.mean(axis=1).var(axis=0, ddof=1)
    return np.sqrt(((half - 1) / half * within + between / half) / within)


def hmc_reference(model, draws, warmup, chains):
    """Independent Metropolis-adjusted HMC in logit coordinates."""
    rng = np.random.default_rng(SEED + 910)
    mode_z = 2 * np.arctanh(model.mode / 2)
    derivative = 1 - model.mode**2 / 4
    covariance_z = model.covariance / np.outer(derivative, derivative)
    factor = np.linalg.cholesky(covariance_z)

    def state(w):
        z = mode_z + matmul(w, factor.T)
        x = 2 * np.tanh(.5 * z)
        log_barrier = -2 * (np.logaddexp(.5 * z, -.5 * z) - np.log(2.))
        margin = -matmul(x, model.design.T)
        potential = np.logaddexp(0., margin).sum(axis=1) - 3 * log_barrier.sum(axis=1)
        grad_x = -matmul(expit(margin), model.design)
        grad_z = grad_x * np.exp(log_barrier) + 3 * np.tanh(.5 * z)
        return potential, matmul(grad_z, factor), z

    w = rng.normal(0, 1.3, (chains, DIM))
    potential, gradient, z = state(w)
    saved = []
    accepted = []
    log_step = np.log(.22)
    average_step = []
    for iteration in range(warmup + draws):
        eps = np.exp(log_step)
        v0 = rng.normal(size=w.shape)
        wp = w.copy()
        v = v0 - .5 * eps * gradient
        for _ in range(int(rng.integers(5, 13))):
            wp += eps * v
            pp, gp, zp = state(wp)
            # Complete full kicks except that the final half is undone below.
            v -= eps * gp
        v += .5 * eps * gp
        log_accept = np.minimum(0., potential + .5 * (v0*v0).sum(axis=1)
                                - pp - .5 * (v*v).sum(axis=1))
        accept = np.log(rng.random(chains)) < log_accept
        w[accept] = wp[accept]
        potential[accept] = pp[accept]
        gradient[accept] = gp[accept]
        z[accept] = zp[accept]
        if iteration < warmup:
            log_step = np.clip(log_step + .045 * (np.exp(log_accept).mean() - .8),
                               np.log(.02), np.log(.6))
            if iteration >= warmup // 2:
                average_step.append(log_step)
            if iteration == warmup - 1:
                log_step = np.mean(average_step)
        else:
            accepted.append(accept.mean())
            saved.append(z.copy())
        if (iteration + 1) % 250 == 0:
            print(f"Reference HMC {iteration+1}/{warmup+draws} step={np.exp(log_step):.3f}",
                  flush=True)
    z = np.swapaxes(np.array(saved), 0, 1)
    x = 2 * np.tanh(.5 * z)
    q = np.sqrt(MIRROR) * arc(z)
    rhat = np.stack((split_rhat(q), split_rhat(x)))
    acceptance = np.mean(accepted)
    print("Reference HMC acceptance", acceptance, "max R-hat Q/X", rhat.max(axis=1),
          flush=True)
    if not np.isfinite(rhat).all() or rhat.max() > 1.05 or acceptance < .5:
        raise ArithmeticError("HMC reference diagnostic failed; increase draws/warmup")
    return q, x, rhat, acceptance, np.exp(log_step)


class ProjectedDistance:
    """Square root of the mean over bases of summed marginal transport costs."""
    def __init__(self, reference, count, batches):
        rng = np.random.default_rng(SEED + 91)
        self.directions = np.column_stack([np.eye(DIM)] +
                                          [np.linalg.qr(rng.normal(size=(DIM, DIM)))[0]
                                           for _ in range(3)])
        self.quantiles = (np.arange(count) + .5) / count
        self.target = []
        self.floor = []
        # Hold out half the independent chains to assess Monte Carlo noise.
        for samples in reference:
            split = samples.shape[0] // 2
            target = samples[:split].reshape(-1, DIM)
            validation = samples[split:].reshape(-1, DIM)
            quantiles = np.quantile(matmul(target, self.directions), self.quantiles, axis=0)
            self.target.append(quantiles)
            costs = []
            for _ in range(REFERENCE_RESAMPLES):
                batch_costs = []
                for _ in range(batches):
                    subset = validation[rng.integers(len(validation), size=count)]
                    batch_costs.append(self.cost(subset, quantiles))
                costs.append(np.mean(batch_costs))
            self.floor.append(np.quantile(costs, [.1, .5, .9]))
        self.floor = np.asarray(self.floor)

    def cost(self, samples, reference):
        projected = np.sort(matmul(samples, self.directions), axis=0)
        return np.sqrt(DIM * np.mean((projected - reference)**2))

    def __call__(self, q, x):
        return np.array([self.cost(samples, target)
                         for samples, target in zip((q, x), self.target)])


def joint_reference_diagnostic(reference, count):
    """Empirical joint W2 between two reference resamples of equal size."""
    rng = np.random.default_rng(901)
    ranges = []
    for samples in reference:
        half = samples.shape[0] // 2
        first = samples[:half].reshape(-1, DIM)
        second = samples[half:].reshape(-1, DIM)
        costs = []
        for _ in range(JOINT_RESAMPLES):
            a = first[rng.integers(len(first), size=count)]
            b = second[rng.integers(len(second), size=count)]
            cost = cdist(a, b, "sqeuclidean")
            i, j = linear_sum_assignment(cost)
            costs.append(np.sqrt(cost[i, j].mean()))
        ranges.append(np.quantile(costs, [.1, .5, .9]))
    return np.asarray(ranges)


def save_results(path, **data):
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **data)
    temporary.replace(path)


def cross(values, tolerance):
    n = 1 + int(np.max(np.flatnonzero(values >= tolerance), initial=-1))
    return n if n < len(values) else None


def summary(label, values, tolerance):
    summary_crossings = [cross(values[:, j], t) for j, t in enumerate(tolerance)]
    print(label, "crossings", summary_crossings, "initial", np.round(values[0], 5),
          "final", np.round(values[-1], 5), flush=True)
    return summary_crossings


def simulate(model, mesh, evaluate, rep, count, mla_steps, umla_steps, workers, pool):
    seed = SEED + 10 * rep
    q0 = initial_positions(model, count, seed)
    x0 = model.to_x(q0)
    initial_energy = np.quantile(model.chart_potential(q0), [.1, .5, .9])
    d0 = evaluate(q0, x0)
    print(f"Batch {rep + 1} initial projected distances {d0}; chart potential {initial_energy}",
          flush=True)

    mla = [d0]
    rng = np.random.default_rng(seed + 1)
    x = x0.copy()
    for _ in range(mla_steps):
        x = model.mla_step(x, rng, ALPHA)
        mla.append(evaluate(model.to_q(x), x))

    umla = [d0]
    pieces = []
    errors = []
    q = q0.copy()
    rng = np.random.default_rng(seed + 2)
    for iteration in range(1, umla_steps + 1):
        q, counts, error = umla_step(mesh, q, rng, pool, workers)
        umla.append(evaluate(q, model.to_x(q)))
        pieces.append(np.median(counts))
        errors.append(error)
        print(f"Batch {rep + 1}, UMLA {iteration}/{umla_steps}: {umla[-1]}; "
              f"median pieces={pieces[-1]:.0f}; max energy error={error:.2g}", flush=True)

    mla, umla = np.asarray(mla), np.asarray(umla)
    summary(f"Batch {rep + 1} MLA", mla, evaluate.floor[:, 2])
    summary(f"Batch {rep + 1} UMLA", umla, evaluate.floor[:, 2])
    return mla, umla, np.asarray(pieces), np.asarray(errors), initial_energy


def run(pilot=False):
    model = Posterior()
    workers = min(int(os.environ.get("WORKERS", min(10, os.cpu_count() or 1))),
                  SAMPLES)
    if workers < 1:
        raise ValueError("WORKERS must be positive")
    samples, batches = (128, 1) if pilot else (SAMPLES, REPS)
    mla_steps, umla_steps = (160, UMLA_STEPS) if pilot else (MLA_STEPS, UMLA_STEPS)
    print("Mode", model.mode, "q scales", model.scales, flush=True)
    qref, xref, rhat, acceptance, stepsize = hmc_reference(
        model, REFERENCE_DRAWS, REFERENCE_WARMUP, REFERENCE_CHAINS)
    evaluate = ProjectedDistance((qref, xref), samples, batches)
    print("Reference resample 10/50/90 percentiles", evaluate.floor, flush=True)
    joint_reference = joint_reference_diagnostic((qref, xref), samples)
    print("Joint empirical reference distances (10/50/90 percentiles)",
          joint_reference, flush=True)
    reference_energy = np.quantile(
        model.chart_potential(qref.reshape(-1, DIM)[::32]), [.1, .5, .9])

    with tempfile.TemporaryDirectory(prefix="wdbc30-flight-") as tmp:
        lib = Path(tmp) / "flight.so"
        subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++14", "-shared",
                        "-fPIC", str(HERE / "flight_nd.cpp"), "-o", str(lib)], check=True)
        mesh = FlightMesh(model, lib, GRID_WIDTH)
        mesh.verify()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = [simulate(model, mesh, evaluate, rep, samples, mla_steps,
                                umla_steps, workers, pool) for rep in range(batches)]

    mla = np.stack([r[0] for r in results], axis=1)
    umla = np.stack([r[1] for r in results], axis=1)
    tolerance = evaluate.floor[:, 2]
    np.testing.assert_allclose(mla[0], umla[0], atol=1e-12, rtol=0)
    summary("MLA four-batch mean" if not pilot else "MLA pilot", mla.mean(axis=1), tolerance)
    summary("UMLA four-batch mean" if not pilot else "UMLA pilot", umla.mean(axis=1), tolerance)
    if not pilot:
        save_results(DATA / "breast_cancer.npz", MLA=mla, UMLA=umla, tolerance=tolerance,
                     floor=evaluate.floor, samples=samples, alpha=ALPHA, r=R, h=H,
                     width=GRID_WIDTH, mode=model.mode, centre=model.centre, scales=model.scales,
                     reference_rhat=rhat, reference_acceptance=acceptance, reference_step=stepsize,
                     reference_energy=reference_energy, joint_reference=joint_reference,
                     initial_energy=np.stack([r[4] for r in results]),
                     pieces=np.stack([r[2] for r in results], axis=1),
                     energy_errors=np.stack([r[3] for r in results], axis=1))
        print("Saved", DATA / "breast_cancer.npz", flush=True)


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    with np.load(DATA / "breast_cancer.npz") as saved:
        curves = {method: saved[method] for method in ("MLA", "UMLA")}
        floor = saved["floor"]
        tolerance = saved["tolerance"]
        np.testing.assert_allclose(curves["MLA"][0], curves["UMLA"][0], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(tolerance, floor[:, 2])
        assert int(saved["samples"]) == SAMPLES
        assert saved["alpha"] == ALPHA and saved["r"] == R and saved["h"] == H
        assert saved["width"] == GRID_WIDTH
        assert saved["reference_rhat"].max() < 1.05 and saved["reference_acceptance"] > .5
        joint_reference = saved["joint_reference"]
        assert joint_reference.shape == (2, 3) and np.isfinite(joint_reference).all()
        assert saved["energy_errors"].max() < 1e-6
        for method, values in curves.items():
            steps = MLA_STEPS if method == "MLA" else UMLA_STEPS
            assert values.shape == (steps + 1, REPS, 2)
            assert np.isfinite(values).all() and (values > 0).all()
            summary(method, values.mean(axis=1), tolerance)

    paper = ROOT / "main.tex"
    if paper.is_file():
        section = paper.read_text().split(r"\label{sec:exp-breast-cancer}")[1].split(r"\section{Conclusion}")[0]
        assert f"${joint_reference[0, 1]:.2f}$" in section
        assert f"${joint_reference[1, 1]:.3f}$" in section
        table = section.split(r"\label{tab:breast-cancer}")[1].split(r"\end{tabular}")[0]
        for j, tag in enumerate((r"$\widehat P_G$", r"$\widehat P_{I_d}$")):
            a, b = [cross(curves[method][:, :, j].mean(axis=1), tolerance[j])
                    for method in ("MLA", "UMLA")]
            assert f"{tag} & ${tolerance[j]:.4f}$ & {a} & {b}" + r"\\" in table

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "axes.edgecolor": "#97a6af",
                         "axes.linewidth": .7, "text.color": "#172e42",
                         "axes.labelcolor": "#172e42", "xtick.color": "#294052",
                         "ytick.color": "#294052", "legend.frameon": False})
    out.mkdir(parents=True, exist_ok=True)
    for j, (suffix, label) in enumerate((("intrinsic", r"$\widehat P_{n,G}$"),
                                         ("euclidean", r"$\widehat P_{n,I_d}$"))):
        fig, ax = plt.subplots(figsize=(4.75, 3.45))
        lo, _, hi = floor[j]
        ax.axhspan(lo, hi, color="#879b9d", alpha=.18, linewidth=0)
        ax.axhline(hi, color="#51585b", ls=(0, (4, 3)), lw=1)
        for method, color, mark in (("MLA", "#264e81", None), ("UMLA", "#bd461c", "o")):
            values = curves[method][:, :, j]
            n = np.arange(len(values))
            ax.fill_between(n, values.min(axis=1), values.max(axis=1),
                            color=color, alpha=.16, linewidth=0)
            ax.plot(n, values.mean(axis=1), color=color, marker=mark, ms=3.6, lw=1.55)
        ax.set_xscale("function", functions=(np.log1p, np.expm1))
        ax.set_xlim(-.065, MLA_STEPS * 1.10)
        ticks = [0, 1, 2, 4, 8, 20, 50, 100, 200, 400, 700]
        ax.set_xticks(ticks, [str(n) for n in ticks])
        ax.set_yscale("log")
        lim, y_ticks = ((2., 60.), [2, 3, 5, 10, 20, 50]) if j == 0 else (
            (.16, 6.), [.2, .3, .5, 1, 2, 5])
        for values in curves.values():
            assert values[:, :, j].min() > lim[0] and values[:, :, j].max() < lim[1]
        ax.set_ylim(*lim)
        ax.set_yticks(y_ticks, labels=[f"{t:g}" for t in y_ticks])
        ax.minorticks_off()
        ax.grid(axis="y", color="#dfe6ea", lw=.65)
        ax.set_ylabel(label, fontsize=14)
        ax.set_xlabel("Outer iterations", fontsize=12)
        handles = [Line2D([], [], color="#264e81", lw=1.8, label="MLA"),
                   Line2D([], [], color="#bd461c", marker="o", ms=4.2, lw=1.6, label="UMLA"),
                   Line2D([], [], color="#51585b", ls=(0, (4, 3)), lw=1, label="Threshold")]
        fig.legend(handles=handles, ncol=3, loc="upper center", columnspacing=1.25)
        fig.subplots_adjust(left=.16, right=.975, top=.87, bottom=.17)
        fig.savefig(out / f"iterations_breast_cancer_{suffix}.pdf", metadata={"CreationDate": None})
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    if args.pilot:
        run(pilot=True)
    else:
        if args.run:
            run()
        plot(args.out)

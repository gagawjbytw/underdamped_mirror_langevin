"""Two-dimensional Bayesian logistic posterior from UCI WDBC, with exact UMLA flights."""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from estimator import centres, matching, schedules, N, REPS, HISTORIES, H
from intrinsic import Mesh, arc, inverse_arc, umla_step

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "code" / "data"
B = 2.0
PRIOR = 2.0
MIRROR = 128.0
R = 6.0
DELTA = 0.06
EXTENT = 16.0
ALPHA = 0.4
MLA_STEPS = 480
UMLA_STEPS = 12
TOL = np.array([0.5, 0.03])
SEED = 67022100


class Posterior:
    def __init__(self):
        path = DATA / "wdbc.data"
        raw = np.loadtxt(path, delimiter=",", usecols=range(2, 32))
        labels = np.loadtxt(path, delimiter=",", usecols=(1,), dtype=str)
        assert raw.shape == (569, 30) and set(labels) == {"M", "B"}
        raw = (raw - raw.mean(axis=0)) / raw.std(axis=0)
        eig, directions = np.linalg.eigh(raw.T @ raw / len(raw))
        eigenvectors = directions[:, -2:][:, ::-1].copy()
        for j in range(2):
            i = np.argmax(np.abs(eigenvectors[:, j]))
            eigenvectors[:, j] *= np.sign(eigenvectors[i, j])
        self.fraction = eig[-2:].sum() / eig.sum()
        predictors = raw @ eigenvectors
        self.design = np.ascontiguousarray(predictors * np.where(labels == "M", 1, -1)[:, None])
        result = minimize(lambda x: self.potential(x[None, :])[0], np.zeros(2),
                          jac=lambda x: self.gradient(x[None, :])[0],
                          bounds=[(-.999 * B, .999 * B)] * 2, method="L-BFGS-B",
                          options={"ftol": 1e-14, "gtol": 1e-9})
        if not result.success:
            raise ArithmeticError(result.message)
        self.mode = result.x
        probabilities = expit(-self.design @ self.mode)
        hessian = self.design.T @ ((probabilities * (1 - probabilities))[:, None] * self.design)
        hessian += np.diag(PRIOR / MIRROR * self.metric(self.mode))
        self.centre = self.to_q(self.mode)
        self.scales = np.sqrt(np.diag(np.linalg.inv(hessian)) * self.metric(self.mode))

    @staticmethod
    def metric(x):
        return 2 * MIRROR * (B * B + x * x) / (B * B - x * x)**2

    @staticmethod
    def to_q(x):
        return np.sqrt(MIRROR) * arc(logit((x + B) / (2 * B)))

    @staticmethod
    def to_x(q):
        return B * np.tanh(0.5 * inverse_arc(q / np.sqrt(MIRROR)))

    def potential(self, x):
        values = []
        for i in range(0, len(x), 2048):
            block = x[i:i+2048]
            z = -block @ self.design.T
            values.append(np.logaddexp(0, z).sum(axis=1) - PRIOR * np.log1p(-(block/B)**2).sum(axis=1))
        return np.concatenate(values)

    def gradient(self, x):
        values = []
        for i in range(0, len(x), 2048):
            block = x[i:i+2048]
            z = -block @ self.design.T
            values.append(-expit(z) @ self.design + 2 * PRIOR * block / (B * B - block * block))
        return np.concatenate(values)

    def mla_step(self, x, rng, alpha):
        y = 2 * x / (B * B - x * x)  # dual coordinate divided by MIRROR
        y += (-alpha * self.gradient(x) + np.sqrt(2 * alpha * self.metric(x)) * rng.standard_normal(x.shape)) / MIRROR
        new = B * B * y / (1 + np.hypot(1, B * y))
        if not np.isfinite(new).all() or np.any(np.abs(new) >= B):
            raise ArithmeticError("MLA left the open box")
        return new

    def reference(self, n):
        """Midpoint quadrature on the entire primal box, with fractional bin masses."""
        x = B * (2 * (np.arange(n) + .5) / n - 1)
        z = np.stack(np.meshgrid(x, x, indexing="ij"), axis=-1)
        f = self.potential(z.reshape(-1, 2)).reshape(n, n)
        w = np.exp(f.min() - f)
        w /= w.sum()
        q = self.to_q(x)
        ref = [[], []]
        row_mass = w.sum(axis=1)
        row_cdf = np.r_[0., row_mass.cumsum()]
        for low, high in zip(np.arange(32)/32, np.arange(1, 33)/32):
            overlaps = np.maximum(0., np.minimum(high, row_cdf[1:]) - np.maximum(low, row_cdf[:-1]))
            active = np.flatnonzero(overlaps > 0)
            weights = w[active] * (overlaps[active]/row_mass[active])[:, None]
            mass = weights.sum(axis=0)
            cdf = np.r_[0., mass.cumsum()]
            edges = np.linspace(0., cdf[-1], 9)
            for result, coord in zip(ref, (q, x)):
                moments0 = (weights * coord[active, None]).sum(axis=0)
                moments1 = mass * coord
                first = np.diff(np.interp(edges, cdf, np.r_[0., moments0.cumsum()]))
                second = np.diff(np.interp(edges, cdf, np.r_[0., moments1.cumsum()]))
                result.extend(np.column_stack((first, second)) / (cdf[-1]/8))
        return tuple(np.array(r) for r in ref)


class PosteriorMesh(Mesh):
    """Use the existing joint triangular flight engine with the logistic potential."""
    def __init__(self, model):
        steps = int(np.ceil(EXTENT / DELTA))
        axis = np.arange(-steps, steps + 1) * DELTA
        self.x, self.y = [m + s * axis for m, s in zip(model.centre, model.scales)]
        axes = np.meshgrid(model.to_x(self.x), model.to_x(self.y), indexing="ij")
        positions = np.stack(axes, axis=-1)
        x = positions.reshape(-1, 2)
        self.V = (model.potential(x) + .5 * np.log(model.metric(x)).sum(axis=1)).reshape(positions.shape[:2])
        if not np.isfinite(self.V).all():
            raise ArithmeticError("invalid grid values")


def simulate(model, mesh, refs, method, rep, alpha, samples, histories, steps, seed=SEED):
    initial_seed, motion_seed, clock_seed = np.random.SeedSequence(seed + rep).spawn(3)
    initial = np.random.default_rng(initial_seed)
    rng = np.random.default_rng(motion_seed)
    q0 = model.centre + model.scales * initial.uniform(-1.6, -1., (samples, 2))

    def distances(q, x):
        return np.array([matching(centres(q), refs[0]), matching(centres(x), refs[1])])

    output = [distances(q0, model.to_x(q0))]
    if method == "MLA":
        x = model.to_x(q0)
        for _ in range(steps):
            x = model.mla_step(x, rng, alpha)
            output.append(distances(model.to_q(x), x))
    else:
        states = [q0] * histories
        for times in schedules(clock_seed, R, steps, histories):
            squared = np.zeros(2)
            for i, tau in enumerate(times):
                states[i], _ = umla_step(mesh, states[i], rng, R * R, tau=tau)
                squared += distances(states[i], model.to_x(states[i]))**2
            output.append(np.sqrt(squared/histories))
    return np.array(output)


def cross(values, tolerance):
    n = 1 + int(np.max(np.flatnonzero(values >= tolerance), initial=-1))
    return n if n < len(values) else None


def summary(label, vals):
    print(label, "crossings:", [cross(vals[:, j], t) for j, t in enumerate(TOL)],
          "initial:", np.round(vals[0], 5), "final:", np.round(vals[-1], 5), flush=True)


def run_job(job):
    method, rep, alpha = job[3:6]
    vals = simulate(*job)
    summary(f"{method} alpha={alpha} batch={rep}", vals)
    return method, alpha, rep, vals


def prepare():
    model = Posterior()
    print("explained variance", model.fraction, "mode", model.mode,
          "q centre", model.centre, "q scales", model.scales, flush=True)
    coarse = model.reference(1024)
    refs = model.reference(2048)
    refinement = np.array([matching(a, b) for a, b in zip(coarse, refs)])
    print("reference refinement distances", refinement, flush=True)
    if np.any(refinement > .02 * TOL):
        raise ArithmeticError("target quadrature requires refinement")
    mesh = PosteriorMesh(model)
    print("mesh", mesh.V.shape, flush=True)
    # Verify exact-flight energy and reversibility on the data-dependent mesh.
    rng = np.random.default_rng(1231)
    q = model.centre + model.scales * rng.normal(size=(256, 2))
    v = rng.normal(size=q.shape)
    t = rng.uniform(.01, H, len(q))
    q1, v1, _ = mesh.move(q, v, t)
    np.testing.assert_allclose(mesh.energy(q, v), mesh.energy(q1, v1), atol=1e-9, rtol=0)
    q2, v2, _ = mesh.move(q1, -v1, t)
    np.testing.assert_allclose(q2, q, atol=1e-8, rtol=0)
    np.testing.assert_allclose(v2, -v, atol=1e-8, rtol=0)
    np.testing.assert_allclose(model.to_x(model.to_q(model.mode)), model.mode, atol=1e-11)
    # Check the full-data gradient and the arclength derivative at an interior point.
    x = model.mode[None, :] - .05
    for j, shift in enumerate(1e-5 * np.eye(2)):
        derivative = (model.potential(x + shift) - model.potential(x - shift)) / (2e-5)
        np.testing.assert_allclose(derivative, model.gradient(x)[:, j], atol=1e-5, rtol=1e-7)
        derivative = (model.to_q(x + shift) - model.to_q(x - shift))[:, j] / (2e-5)
        np.testing.assert_allclose(derivative, np.sqrt(model.metric(x)[:, j]), rtol=1e-7)
    return model, mesh, refs


def run(pilot=False):
    model, mesh, refs = prepare()
    if pilot:
        samples, histories = 2048, 8
        jobs = [("MLA", 0, a, 160) for a in (.2, .4, .6, .8, 1.0)] + [("UMLA", 0, 0., UMLA_STEPS)]
        seed = SEED + 1_000_000
    else:
        samples, histories = N, HISTORIES
        jobs = [(method, rep, ALPHA if method == "MLA" else 0., MLA_STEPS if method == "MLA" else UMLA_STEPS)
                for method in ("MLA", "UMLA") for rep in range(REPS)]
        seed = SEED
    args = [(model, mesh, refs, method, rep, alpha, samples, histories, steps, seed)
            for method, rep, alpha, steps in jobs]
    with ProcessPoolExecutor(max_workers=min(int(os.environ.get("WORKERS", "4")), len(args))) as executor:
        results = list(executor.map(run_job, args))
    if pilot:
        return
    curves = {method: np.stack([v for m, a, rep, v in results if m == method], axis=1)
              for method in ("MLA", "UMLA")}
    np.testing.assert_allclose(curves["MLA"][0], curves["UMLA"][0], atol=1e-12, rtol=0)
    temporary = DATA / "breast_cancer.tmp.npz"
    np.savez(temporary, **curves, alpha=ALPHA, tolerance=TOL,
             mode=model.mode, centre=model.centre, scales=model.scales, fraction=model.fraction,
             samples=samples, histories=histories)
    temporary.replace(DATA / "breast_cancer.npz")


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    with np.load(DATA / "breast_cancer.npz") as saved:
        curves = {method: saved[method] for method in ("MLA", "UMLA")}
        np.testing.assert_allclose(curves["MLA"][0], curves["UMLA"][0], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(saved["tolerance"], TOL)
        assert saved["alpha"] == ALPHA
        assert int(saved["samples"]) == N and int(saved["histories"]) == HISTORIES
        for method, vals in curves.items():
            steps = MLA_STEPS if method == "MLA" else UMLA_STEPS
            assert vals.shape == (steps + 1, REPS, 2) and np.isfinite(vals).all() and (vals > 0).all()
            summary(method, vals.mean(axis=1))
    paper = ROOT / "main.tex"
    if paper.is_file():
        table = paper.read_text().split(r"\label{tab:breast-cancer}")[1].split(r"\end{tabular}")[0]
        for j, tag in enumerate((r"$\WG$", r"$\WE$")):
            a, b = [cross(curves[method][:, :, j].mean(axis=1), TOL[j]) for method in ("MLA", "UMLA")]
            assert f"{tag} & ${TOL[j]:.2f}$ & {a} & {b}" + r"\\" in table
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                         "axes.edgecolor": "#97a6af", "axes.linewidth": .7, "text.color": "#172e42",
                         "axes.labelcolor": "#172e42", "xtick.color": "#294052", "ytick.color": "#294052",
                         "legend.frameon": False})
    out.mkdir(exist_ok=True)
    for j, (suffix, label) in enumerate((("intrinsic", r"$\mathcal{W}_{2,G}$"), ("euclidean", r"$\mathcal{W}_2$"))):
        fig, ax = plt.subplots(figsize=(4.75, 3.45))
        for method, color, mark in (("MLA", "#264e81", None), ("UMLA", "#bd461c", "o")):
            vals = curves[method][:, :, j]
            n = np.arange(len(vals))
            ax.fill_between(n, vals.min(axis=1), vals.max(axis=1), color=color, alpha=.16, linewidth=0)
            ax.plot(n, vals.mean(axis=1), color=color, marker=mark, ms=3.6, lw=1.55)
        ax.axhline(TOL[j], color="#51585b", ls=(0, (4, 3)), lw=1)
        ax.set_xscale("function", functions=(np.log1p, np.expm1))
        end = len(curves["MLA"]) - 1
        ax.set_xlim(-.065, end * 1.10)
        ticks = [n for n in (0, 1, 2, 4, 8, 20, 50, 100, 200, 400) if n <= end]
        ax.set_xticks(ticks, [str(n) for n in ticks])
        ax.set_yscale("log")
        lim, yticks = ((.1, 12), [.1, .2, .5, 1, 2, 5, 10]) if j == 0 else ((.004, .35), [.005, .01, .03, .1, .3])
        for vals in curves.values():
            assert vals[:, :, j].min() > lim[0] and vals[:, :, j].max() < lim[1]
        ax.set_ylim(*lim)
        ax.set_yticks(yticks, labels=[f"{t:g}" for t in yticks])
        ax.minorticks_off()
        ax.grid(axis="y", color="#dfe6ea", lw=.65)
        ax.set_ylabel(label, fontsize=14)
        ax.set_xlabel("Outer iterations", fontsize=12)
        handles = [Line2D([], [], color="#264e81", lw=1.8, label="MLA"),
                   Line2D([], [], color="#bd461c", marker="o", ms=4.2, lw=1.6, label="UMLA (bound)"),
                   Line2D([], [], color="#51585b", ls=(0, (4, 3)), lw=1, label="Tolerance")]
        fig.legend(handles=handles, ncol=3, loc="upper center", columnspacing=1.1)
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

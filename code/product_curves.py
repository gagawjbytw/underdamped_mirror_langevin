"""Direct centroid transport for both algorithms on the 100-dimensional targets."""
from pathlib import Path
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import qmc
from estimator import H, HISTORIES, N, REPS, CELLS, schedules, scalar_matching, mean_cost

ROOT = Path(__file__).resolve().parents[1]
from product_kernel import (arc, inverse_arc, midpoint, box_t, factors, normal_bins,
                            box_bins, BITS, normals, field, engine, build)

DATA = ROOT / 'code' / 'data'
# Step sizes fixed in the exploratory run. Metric order is intrinsic, Euclidean.
ALPHA = {'identity': (.70, .70), 'newton': (.15, .025), 'box': (.07, .13)}
STEPS = {'identity': 2600, 'newton': 1000, 'box': 400}
DX = .65*100**(-.25)
TOL = .50
END = 16


def net(rng, ticks):
    u = qmc.Sobol(ticks+1, scramble=True, seed=int(rng.integers(2**30)))
    q = u.random_base2(N.bit_length()-1)
    return np.asarray(q[np.argsort(q[:, 0]), 1:]*2**BITS, dtype=np.uint32, order='C')


def simulate(job):
    case, rep, i, alpha = job
    box = case == 'box'
    s = np.sqrt(i)
    seed = 371401 + rep*1000 + i
    rng = np.random.default_rng(seed)
    scale = np.full(2, s) if case == 'identity' else factors(case)[::-1]
    ref = (box_bins(CELLS), 2*midpoint(CELLS)-1) if box else (normal_bins(CELLS),)*2
    z = np.sort(rng.uniform(-1.6, -1., N))
    def measure(q):
        if box:
            return np.array([scalar_matching(q, ref[0]), scalar_matching(box_t(q), ref[1])])
        return np.stack([scalar_matching(q, ref[0])]*2)
    results = [measure(z[None, :])[:, 0]**2]
    if alpha:
        # Independent random digital shifts of a scrambled two-dimensional net.
        base = net(rng, 1)[:, 0].copy()
        ranks = np.arange(N, dtype=np.uint32)
        y = np.sinh(inverse_arc(z)) if box else z
        for _ in range(STEPS[case]):
            shifts = rng.integers(2**BITS, size=2, dtype=np.uint32)
            xi = normals()[base[ranks ^ (shifts[0] % N)] ^ shifts[1]]
            if box:
                w = np.hypot(1., y)
                y += np.sqrt((2*alpha)*w*(1+w))*xi
            else:
                y = (1-alpha/(s*s))*y + (np.sqrt(2*alpha)/s)*xi
            y.sort()
            if box:
                q = arc(np.arcsinh(y))
                t = y/(1+np.hypot(1., y))
                d = [scalar_matching(q, ref[0]), scalar_matching(t, ref[1])]
            else:
                d = [scalar_matching(y, ref[0])]*2
            results.append(np.square(d))
    else:
        r = 10. if case == 'identity' else 1.
        ticks = int(np.ceil(3*r/H))
        beta = np.exp(-H/(2*r))
        f, m = field(DX, case)
        q = np.tile(z, (HISTORIES, 1))
        # The entire vector has one random time. All coordinates use the same
        # history in a row, but independent randomized nets for distinct kernels.
        for tau in schedules(912730+rep, r, END):
            u = net(rng, ticks)
            shift = rng.integers(2**BITS, size=(HISTORIES, ticks+1), dtype=np.uint32)
            shift[:, 0] %= N
            pieces = engine().step(HISTORIES, N, ticks, q, tau, s, H, beta, DX,
                                   f, m, u, shift, normals())
            if pieces < 0 or not np.isfinite(q).all():
                raise ArithmeticError('invalid grid flight')
            results.append(mean_cost(measure(q)))
    costs = np.array(results)*scale**2
    assert np.isfinite(costs).all()
    return costs


def jobs():
    for case in ('box', 'newton', 'identity'):
        for i in range(1, 101 if case == 'identity' else 2):
            for rep in range(REPS):
                for alpha in [0., *dict.fromkeys(ALPHA[case])]:
                    yield case, rep, i, alpha


def key(job):
    case, rep, i, alpha = job
    return f'{case}-{rep}-{i}-{alpha}'


def pack(results):
    """Save all block costs, including each separate frequency for G = I."""
    raw = {}
    for j, (job, cost) in enumerate(zip(jobs(), results)):
        if j % 20 == 0:
            print(j, key(job), flush=True)
        raw[key(job)] = cost[:, :1] if job[0] == 'identity' else cost
    assert len(raw) == len(list(jobs()))
    np.savez_compressed(DATA / 'product_costs.npz', **raw)


def totals():
    rows = {}
    with np.load(DATA / 'product_costs.npz') as raw:
        assert set(raw.files) == {key(job) for job in jobs()}
        for job in jobs():
            case, rep, i, alpha = job
            c = raw[key(job)]
            steps = STEPS[case] if alpha else END
            assert c.shape == (steps+1, 1 if case == 'identity' else 2)
            assert np.isfinite(c).all() and (c >= 0).all()
            # When G = I the two distances coincide. Use the single saved
            # column in both metric slots.
            if (case, alpha) not in rows:
                rows[case, alpha] = np.zeros((steps+1, 2, REPS))
            rows[case, alpha][:, :, rep] += c
    for (case, alpha), costs in rows.items():
        method = 'MLA' if alpha else 'UMLA'
        for k, metric in enumerate(('intrinsic', 'euclidean')):
            if not alpha or alpha == ALPHA[case][k]:
                yield (case, method, alpha, metric), np.sqrt(costs[:, k])


def combine():
    with (DATA / 'product.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['case', 'method', 'alpha', 'iteration', 'metric',
                    *[f'batch_{k+1}' for k in range(REPS)], 'mean', 'min', 'max'])
        for (case, method, alpha, metric), v in totals():
            for j, a in enumerate(v):
                w.writerow([case, method, alpha, j, metric, *a, a.mean(), a.min(), a.max()])


if __name__ == '__main__':
    DATA.mkdir(exist_ok=True, parents=True)
    if '--combine' not in sys.argv:
        build()
        with ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS', '8'))) as pool:
            pack(pool.map(simulate, jobs()))
    combine()


"""Equal-mass centroid transport, conditional on the observation schedule."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

N = 16384
REPS = 4
CELLS = 256
HISTORIES = 64
H = 2.
WINDOW_WEIGHT = 7 / 8
WINDOW = (1.5, 2.1)


def schedules(seed, r, steps, rows=HISTORIES):
    """Independent, randomly stratified uniforms at each outer iteration."""
    rng = np.random.default_rng(seed)
    ticks = int(np.ceil(3*r/H))
    for _ in range(steps):
        u = (rng.permutation(rows) + rng.random(rows)) / rows
        v = (u-WINDOW_WEIGHT) * (2/(1-WINDOW_WEIGHT))
        t = np.where(u < WINDOW_WEIGHT,
                     r*(WINDOW[0]+(WINDOW[1]-WINDOW[0])*u/WINDOW_WEIGHT),
                     np.where(v < 1, H*ticks*v, H*(1+np.floor((v-1)*ticks))))
        assert np.all((t > 0) & (t <= H*ticks))
        yield t


def centres(z, strips=32, groups=8):
    """Split a joint sample by slow rank, then by conditional fast rank."""
    i = np.argsort(z[:, 0]).reshape(strips, -1)
    j = np.take_along_axis(i, np.argsort(z[i, 1], axis=1), axis=1)
    return z[j].reshape(strips*groups, -1, 2).mean(axis=1)


def matching(a, b):
    """Optimal matching between equally weighted centroid clouds."""
    if a.shape[-1] == 1:
        # For sorted scalar centroids the optimal permutation is the identity.
        return np.sqrt(np.mean((a[..., 0]-b[..., 0])**2, axis=-1))
    cost = cdist(a-a.mean(axis=0), b-b.mean(axis=0), "sqeuclidean")
    i, j = linear_sum_assignment(cost)
    return np.sqrt(np.mean(np.sum((a[i]-b[j])**2, axis=1)))


def scalar_matching(sorted_samples, reference):
    """One scalar block per row. Both the sample and reference are in rank order."""
    c = sorted_samples.reshape(*sorted_samples.shape[:-1], len(reference), -1).mean(axis=-1)
    return matching(c[..., None], reference[:, None])


def mean_cost(distances):
    """Mean squared transport distance over observation schedules, per block."""
    return np.mean(np.square(distances), axis=-1)

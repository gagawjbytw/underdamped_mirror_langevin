"""Full-dimensional kinetic mirror flights and full-gradient MLA for coupled targets."""

from fractions import Fraction
import numpy as np
from estimator import (N, REPS, H, WINDOW, WINDOW_WEIGHT, HISTORIES,
                       centres, matching, schedules, mean_cost)
from functools import lru_cache
from scipy.special import betaincinv, ndtri, expit, logit, xlogy
from scipy.integrate import cumulative_trapezoid


def arc(z):
    s = np.sinh(z / 2)
    return 2 * np.arcsinh(np.sqrt(2) * s) - np.sqrt(2) * np.arctanh(s / np.sqrt(1 + 2 * s * s))


def inverse_arc(u):
    z = u + (np.sqrt(2) * np.arctanh(1 / np.sqrt(2)) - np.log(2)) * np.tanh(u)
    for _ in range(4):
        x = expit(z)
        z -= (arc(z) - u) / np.sqrt(1 - 2 * x * (1 - x))
    if np.max(np.abs(arc(z) - u)) > 2e-11:
        raise FloatingPointError("inverse arclength")
    return z


ETA = 0.2
NAMES = ("normal", "gamma", "beta", "orthant", "binary")
R1_SQ_VALUES = (16, 32, 64, 128)
METHODS = ("MLA", "UMLA")
ALPHA = 0.8
EPS = 0.50
EPS_X = {"normal": 0.50, "beta": 0.03, "binary": 0.012}
EPOCHS = 12


def relative_condition_number(r1_sq):
    """M/m for the coupled targets with M = 13/8 and m = 3/(8 r_1^2)."""
    return Fraction(13 * r1_sq, 3)


def entropy(x):
    return xlogy(x, 2 * x) + xlogy(1 - x, 2 * (1 - x))


class Coordinate:
    """One coordinate. z is the affine normalization y / C of the MLA variable."""

    def __init__(self, name, r1_sq, slow):
        self.name = name
        self.r = np.sqrt(r1_sq) if slow else 1.0
        self.l = 1 / self.r**2
        self.B = 2.0 * r1_sq if name in ("gamma", "beta") else 32.0 * r1_sq if name == "binary" else 1.0
        self.b = np.sqrt(self.B)
        self.a = 3.0 if slow else 2.0 * r1_sq + 1
        self.C = self.B
        self.L = self.b / self.r
        self.center = 2 * np.sqrt(32.0)

    def q(self, x):
        if self.name == "normal":
            return x
        if self.name == "gamma":
            return self.b * np.log(x / self.a)
        if self.name == "beta":
            return self.b * arc(logit(x))
        if self.name == "orthant":
            return 2 * np.sqrt(x) - self.center * self.r
        return self.b * np.arcsin(2 * x - 1)

    def x(self, q):
        if self.name == "normal":
            return q
        if self.name == "gamma":
            return self.a * np.exp(q / self.b)
        if self.name == "beta":
            return expit(inverse_arc(q / self.b))
        if self.name == "orthant":
            return (q + self.center * self.r) ** 2 / 4
        return (1 + np.sin(q / self.b)) / 2

    def potential(self, q):
        if self.name == "normal":
            return 0.5 * (q / self.r) ** 2
        if self.name == "gamma":
            z = q / self.b
            return self.a * (np.expm1(z) - z)
        if self.name == "beta":
            z = inverse_arc(q / self.b)
            log4w = -2 * np.log(np.cosh(0.5 * z))
            return -self.a * log4w + 0.5 * np.log(2 - np.exp(log4w))
        if self.name == "orthant":
            t = (q / self.r + self.center) ** 2 / 4
            return t * (np.log(t / 32) - 1) + 32 - 0.5 * np.log(t / 32)
        z = q / self.b
        return self.L**2 * entropy((1 + np.sin(z)) / 2) - np.log(np.cos(z))

    def force(self, q):
        z = q / self.r
        if self.name == "normal":
            return -z / self.r
        if self.name == "gamma":
            return -self.a / self.b * np.expm1(z / self.L)
        if self.name == "beta":
            x = expit(inverse_arc(z / self.L))
            w = x * (1 - x)
            D = 1 - 2 * w
            return (1 - 2 * x) * (self.a + w / D) / (self.b * np.sqrt(D))
        if self.name == "orthant":
            v = z + self.center
            return (1 / v - 0.5 * v * np.log(v * v / 128)) / self.r
        t = z / self.L
        return -(self.L**2 * np.cos(t) * np.arctanh(np.sin(t)) + np.tan(t)) / self.b

    def params(self, x):
        # Mirror coordinate, gradient and root Hessian in the same affine scale.
        if self.name == "normal":
            return x, self.l * x, 1.0
        if self.name == "gamma":
            return -1 / x, (1 - (self.a - 1) / x) / self.B, 1 / (x * self.b)
        if self.name == "beta":
            w = x * (1 - x)
            z = (2 * x - 1) / w
            return z, (self.a - 1) * z / self.B, np.sqrt(1 - 2 * w) / w / self.b
        if self.name == "orthant":
            return np.log(x), self.l * np.log(x * self.l / 32), 1 / np.sqrt(x)
        z = logit(x)
        return z, self.l * z, 1 / (self.b * np.sqrt(x * (1 - x)))

    def inv_z(self, z):
        if self.name == "normal":
            return z
        if self.name == "gamma":
            return -1 / z
        if self.name == "beta":
            return 0.5 + z / (2 * (2 + np.hypot(2, z)))
        if self.name == "orthant":
            return np.exp(z)
        return expit(z)

    def quantile(self, t):
        """Base quantiles for the three models with symmetric marginals."""
        if self.name == "normal":
            return self.r * ndtri(t)
        if self.name == "beta":
            return self.q(betaincinv(self.a, self.a, t))
        if self.name != "binary":
            raise ValueError(f"No experimental reference for {self.name}")
        x = np.linspace(0.0, 1.0, 2**17 + 1)
        f = self.L**2 * entropy(x)
        cdf = cumulative_trapezoid(np.exp(-f), x, initial=0.0)
        return self.q(np.interp(t, cdf / cdf[-1], x))


def feature(p, x):
    """Interaction and x derivative, in the original position coordinate."""
    if p.name in ("gamma", "orthant"):
        c = 1 if p.name == "gamma" else p.r**2
        return x / (x+c), c / (x+c)**2
    scale = {"normal": 1/p.r, "beta": np.sqrt(8)*p.L, "binary": 2*p.L}[p.name]
    b = np.tanh(scale * (x - (0 if p.name == "normal" else .5)))
    return b, scale*(1-b*b)


def knots(p, s):
    """u=F(s), using a uniform auxiliary grid and no artificial walls."""
    if p.name in ("normal", "beta"):
        return s
    if p.name == "binary":
        return p.L * np.arctan(np.sinh(s / p.L))
    raise ValueError(f"No experimental grid for {p.name}")


@lru_cache(maxsize=1)
def _flight():
    """Compile the two-dimensional flight engine outside the source tree."""
    import ctypes as ct
    import os, subprocess, tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp)/'flight.so'
        subprocess.run([os.environ.get('CXX','c++'), '-std=c++14', '-O3', '-fPIC',
                        '-shared', str(Path(__file__).with_name('flight.cpp')), '-o', str(lib)],
                       check=True)
        f = ct.CDLL(str(lib)).fly
    vec = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
    cnt = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
    f.argtypes = [ct.c_int]*3+[vec]*6+[cnt]
    f.restype = ct.c_int
    return f


class Mesh:
    """Joint affine interpolation on triangles, with no endpoint clipping."""
    def __init__(self, ps, delta):
        n = int(np.ceil(36/delta))
        axis = np.arange(-n,n+1)*delta
        self.x, self.y = [p.r*knots(p, axis) for p in ps]
        a,b = ps
        u = feature(a,a.x(self.x))[0]
        v = feature(b,b.x(self.y))[0]
        self.V = (a.potential(self.x)[:,None] + b.potential(self.y)[None,:]
                  - np.log1p(ETA*u[:,None]*v[None,:]))
        if not (np.isfinite(self.V).all() and np.all(np.diff(self.x)>0)
                and np.all(np.diff(self.y)>0)):
            raise ValueError("mesh precision")

    def energy(self, q, v):
        x,y=q.T
        i,j=np.searchsorted(self.x,x)-1,np.searchsorted(self.y,y)-1
        a=(x-self.x[i])/(self.x[i+1]-self.x[i])
        b=(y-self.y[j])/(self.y[j+1]-self.y[j])
        return (.5*(v*v).sum(axis=1)+(1-np.maximum(a,b))*self.V[i,j]
                +np.minimum(a,b)*self.V[i+1,j+1]+np.maximum(a-b,0)*self.V[i+1,j]
                +np.maximum(b-a,0)*self.V[i,j+1])

    def move(self, q, v, dt):
        q,v=[np.array(z,dtype=float,order='C',copy=True) for z in (q,v)]
        n=len(q)
        if q.shape!=(n,2) or v.shape!=q.shape: raise ValueError("phase shape")
        dt=np.ascontiguousarray(np.broadcast_to(dt,(n,)),dtype=float)
        if not np.all(dt>=0): raise ValueError("negative time")
        cnt=np.zeros(n,np.int32)
        err=_flight()(n,len(self.x),len(self.y),self.x,self.y,self.V,q,v,dt,cnt)
        if err: raise ArithmeticError(f"joint flight error {err}")
        return q,v,cnt


def umla_step(mesh, q, rng, r_squared, h=H, *, choice=None, tau=None):
    """One unadjusted UMLA trajectory with a shared time for both coordinates."""
    n=len(q)
    r=np.sqrt(r_squared)
    ticks=int(np.ceil(3*r/h))
    if tau is not None:
        lengths=np.full(n, int(np.ceil(tau/h)), dtype=int)
        last=tau-h*(lengths-1)
    else:
        lengths=rng.integers(1,ticks+1,n)
        last=h*np.where(rng.random(n)<.5,rng.random(n),1.)
        # The remaining mass is split equally between uniform times and clock ticks.
        use_window=choice.random(n)>=1-WINDOW_WEIGHT
        t=choice.uniform(WINDOW[0]*r,WINDOW[1]*r,size=n)
        ell=np.ceil(t/h).astype(lengths.dtype)
        lengths=np.where(use_window,ell,lengths)
        last=np.where(use_window,t-h*(ell-1),last)
    if lengths.min()<1 or lengths.max()>ticks or last.min()<0 or last.max()>h:
        raise ArithmeticError("observation time outside flight schedule")
    v=rng.standard_normal((n,2))
    beta=np.exp(-h/(2*r))
    pieces=np.zeros(n,dtype=np.int32)
    q=q.copy()
    for j in range(1,ticks+1):
        active=np.flatnonzero(lengths>=j)
        if not len(active): break
        dt=np.where(lengths[active]==j,last[active],h)
        q[active],vp,counts=mesh.move(q[active],v[active],dt)
        pieces[active]+=counts
        v[active]=beta*vp+np.sqrt(1-beta**2)*rng.standard_normal(vp.shape)
    return q,pieces


def mla_step(p, x, rng, other, alpha=ALPHA):
    """The original unfiltered Zhang et al. update. Any failure stops the run."""
    if p.name not in EPS_X:
        raise ValueError(f"No MLA comparison for {p.name}")
    y, d, g = p.params(x)
    b, db = feature(p, x)
    d = d - ETA * db * other / (1+ETA*b*other) / p.C
    xi = rng.standard_normal(len(x))
    u = y - alpha * d + np.sqrt(2 * alpha) * g * xi
    if not np.isfinite(u).all():
        raise ArithmeticError("invalid MLA proposal")
    xp = p.inv_z(u)
    if p.name != "normal" and not ((xp > 0) & (xp < 1)).all():
        raise ArithmeticError("invalid floating point inverse")
    return xp


SLOW, FAST = 32, 8


@lru_cache(maxsize=16)
def reference(name, r1_sq, n=65536, strips=SLOW, groups=FAST):
    # Integrate on the two baseline quantile axes. The slow marginal is exact.
    ps = [Coordinate(name, r1_sq, slow) for slow in (True, False)]
    t = (np.arange(n)+.5)/n
    q = [p.quantile(t) for p in ps]
    x = [p.x(v) for p, v in zip(ps, q)]
    b, c = [feature(p, v)[0] for p, v in zip(ps, x)]
    edges = np.linspace(0, 1, groups+1)
    ref = [[], []]
    for idx in np.arange(n).reshape(strips, -1):
        # Conditional fast quantile bins within this slow strip.
        bbar = b[idx].mean()
        weights = 1 + ETA * bbar * c
        cdf = np.r_[0, weights.cumsum()]/n
        cdf[-1] = 1
        def bins(v):
            return groups*np.diff(np.interp(edges, cdf, np.r_[0, v.cumsum()]/n))
        cbins = bins(c)
        for store, z in zip(ref, (q, x)):
            slow = z[0][idx]
            first = slow.mean() + ETA*((slow-slow.mean())*b[idx]).mean()*cbins
            store.extend(zip(first, bins(z[1]*weights)))
    return tuple(np.array(z) for z in ref)


def simulate(job, strips=SLOW, groups=FAST, segment_means=None, *, seed_offset=0, histories=HISTORIES):
    name, r1_sq, method, rep = job
    seed = 8200000 + 10000*NAMES.index(name) + 10*r1_sq + rep + seed_offset
    if name not in EPS_X or method not in METHODS:
        raise ValueError("Use a model and method from the two comparison figures")
    ps = [Coordinate(name, r1_sq, slow) for slow in (True, False)]
    refs = reference(name, r1_sq, strips=strips, groups=groups)
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    q = [p.r*r.uniform(-1.6, -1, size=N) for p, r in zip(ps, streams)]
    x = [p.x(v) for p, v in zip(ps, q)]
    if method == "UMLA":
        mesh = Mesh(ps, .65*r1_sq**(-.25))
        states = [np.column_stack(q)] * histories
        clocks = schedules(seed + 40_000_000, np.sqrt(r1_sq), EPOCHS, histories)
    def score(z, ref):
        return matching(centres(z, strips, groups), ref)
    def distances(z, positions):
        wg = score(z, refs[0])
        we = wg if name == "normal" else score(positions, refs[1])
        return [wg, we]
    out = [distances(np.column_stack(q), np.column_stack(x))]
    if method == "UMLA":
        for times in clocks:
            values = []
            for i, tau in enumerate(times):
                z, counts = umla_step(mesh, states[i], streams[0], r1_sq, tau=tau)
                if segment_means is not None:
                    segment_means.append(float(counts.mean()))
                states[i] = z
                positions = np.column_stack([p.x(v) for p, v in zip(ps, z.T)])
                values.append(distances(z, positions))
            out.append(np.sqrt(mean_cost(np.asarray(values).T)))
    else:
        for j in range(10*r1_sq):
            old = [feature(p, v)[0] for p, v in zip(ps, x)]
            x = [mla_step(ps[i], x[i], streams[i], old[1-i]) for i in range(2)]
            q = [p.q(v) for p, v in zip(ps, x)]
            out.append(distances(np.column_stack(q), np.column_stack(x)))
    return np.asarray(out)

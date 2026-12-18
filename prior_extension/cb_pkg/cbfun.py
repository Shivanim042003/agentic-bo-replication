"""Constrained Hartmann-6 and bi-objective GP-sample problems for the AGENT runs.
Same definitions as our backend-only runs (bench_new.py): the Hartmann constraint is an ASSUMED stand-in
(the paper does not define it); GP samples use 1028 random Fourier features, lengthscale 0.2."""
import math
import numpy as np

_A = np.array([[10, 3, 17, 3.5, 1.7, 8], [0.05, 10, 17, 0.1, 8, 14],
               [3, 3.5, 1.7, 10, 17, 8], [17, 8, 0.05, 10, 0.1, 14]])
_P = 1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886], [2329, 4135, 8307, 3736, 1004, 9991],
                      [2348, 1451, 3522, 2883, 3047, 6650], [4047, 8828, 8732, 5743, 1091, 381]])
_ALPHA = np.array([1.0, 1.2, 3.0, 3.2])
NAMES = {"cons_hartmann6": (6, 100), "gp_bo2": (2, 40), "gp_bo4": (4, 60), "gp_bo6": (6, 80), "gp_bo8": (8, 120)}


def hartmann6(x):
    x = np.asarray(x, float)
    return float(-np.sum(_ALPHA * np.exp(-np.sum(_A * (x - _P) ** 2, axis=1))))


def cons_c(x):
    return 0.6 - (x[0] + x[1])          # feasible when <= 0


_FSTAR = []


def fstar():
    if not _FSTAR:
        from scipy.optimize import minimize
        rng = np.random.default_rng(0)
        best = 1e9
        for _ in range(300):
            r = minimize(hartmann6, rng.random(6), method="SLSQP", bounds=[(0, 1)] * 6,
                         constraints=[{"type": "ineq", "fun": lambda x: -(cons_c(x))}])
            if r.success and cons_c(r.x) <= 1e-9 and r.fun < best:
                best = r.fun
        _FSTAR.append(best)
    return _FSTAR[0]


class GPPaths:
    def __init__(self, d, seed, M=1028, ls=0.2):
        rng = np.random.default_rng(10_000 + seed)
        self.th = rng.normal(0, 1.0 / ls, size=(2, M, d))
        self.tau = rng.uniform(0, 2 * math.pi, size=(2, M))
        self.w = rng.normal(size=(2, M))
        self.M = M

    def __call__(self, x):
        z = np.cos(self.th @ np.asarray(x, float) + self.tau)
        return tuple(float(v) for v in math.sqrt(2.0 / self.M) * (self.w * z).sum(axis=1))


def hv2d(points_min, ref=(0.0, 0.0)):
    pts = sorted({(-a, -b) for a, b in points_min if a < ref[0] and b < ref[1]}, reverse=True)
    hv, prev_y = 0.0, 0.0
    for a, b in pts:
        if b > prev_y:
            hv += a * (b - prev_y)
            prev_y = b
    return hv


class Problem:
    """evaluate(x) -> (metrics dict, curve value). curve = best-feasible regret (nan until a feasible
    point is found) for the constrained problem, hypervolume so far for the bi-objective ones."""
    def __init__(self, name, seed):
        self.name, self.seed = name, seed
        self.dim, self.budget = NAMES[name]
        self.cons = name == "cons_hartmann6"
        if self.cons:
            self.best, self.fs = None, fstar()
        else:
            self.fn, self.pts = GPPaths(self.dim, seed), []

    def evaluate(self, x):
        if self.cons:
            f, c = hartmann6(x), cons_c(x)
            if c <= 0:
                self.best = f if self.best is None else min(self.best, f)
            return {"f": f, "c": c}, (float("nan") if self.best is None else self.best - self.fs)
        f1, f2 = self.fn(x)
        self.pts.append((f1, f2))
        return {"f1": f1, "f2": f2}, hv2d(self.pts)


def task_text(name, budget):
    dim = NAMES[name][0]
    head = "The function has %d parameters x0..x%d, each in [0, 1]. " % (dim, dim - 1)
    if name == "cons_hartmann6":
        return head + ("Each evaluation returns two metrics: f, the objective to minimize, and c, a constraint value. "
                       "A point is feasible when c <= 0. Minimize f among feasible points. "
                       "Your evaluation budget is %d. Begin." % budget)
    return head + ("Each evaluation returns two metrics, f1 and f2, and both are to be minimized. "
                   "They cannot in general be minimized together, so find a good set of trade-off points. "
                   "The score is the hypervolume dominated by your best points relative to the reference point (0, 0), "
                   "that is the area of the region with f1 < 0 and f2 < 0 that your points dominate. "
                   "Your evaluation budget is %d. Begin." % budget)

"""New benchmarks (our own constructions).

gp_paths(d, seed)   : two independent approximate SE-GP sample paths (random Fourier features,
                      M=1028, lengthscale 0.2) on [0,1]^d, both MINIMIZED; quality = hypervolume of
                      the dominated region measured against (0,0) in the maximization frame (-f).
                      Construction follows appendix A.1 of the paper; the frame convention is our reading.
cons_hartmann6      : Hartmann-6 with an ASSUMED constraint c(x) = 0.6 - (x1 + x2) <= 0
                      (the paper's constraint function is not published). Not the paper's benchmark.
"""
import math
import numpy as np

_A = np.array([[10, 3, 17, 3.5, 1.7, 8], [0.05, 10, 17, 0.1, 8, 14],
               [3, 3.5, 1.7, 10, 17, 8], [17, 8, 0.05, 10, 0.1, 14]])
_P = 1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886], [2329, 4135, 8307, 3736, 1004, 9991],
                      [2348, 1451, 3522, 2883, 3047, 6650], [4047, 8828, 8732, 5743, 1091, 381]])
_ALPHA = np.array([1.0, 1.2, 3.0, 3.2])


def hartmann6(x):
    x = np.asarray(x, float)
    return float(-np.sum(_ALPHA * np.exp(-np.sum(_A * (x - _P) ** 2, axis=1))))


def cons_c(x):
    return 0.6 - (x[0] + x[1])          # feasible when <= 0


def constrained_optimum(n_starts=300, seed=0):
    from scipy.optimize import minimize
    rng = np.random.default_rng(seed)
    best = (1e9, None)
    for _ in range(n_starts):
        x0 = rng.random(6)
        r = minimize(hartmann6, x0, method="SLSQP", bounds=[(0, 1)] * 6,
                     constraints=[{"type": "ineq", "fun": lambda x: -(cons_c(x))}])
        if r.success and cons_c(r.x) <= 1e-9 and r.fun < best[0]:
            best = (r.fun, r.x)
    return best


class GPPaths:
    def __init__(self, d, seed, M=1028, ls=0.2):
        rng = np.random.default_rng(10_000 + seed)
        self.th = rng.normal(0, 1.0 / ls, size=(2, M, d))
        self.tau = rng.uniform(0, 2 * math.pi, size=(2, M))
        self.w = rng.normal(size=(2, M))
        self.M = M

    def __call__(self, x):
        x = np.asarray(x, float)
        z = np.cos(self.th @ x + self.tau)                   # (2, M)
        return tuple(float(v) for v in math.sqrt(2.0 / self.M) * (self.w * z).sum(axis=1))


def hv2d(points_min, ref=(0.0, 0.0)):
    """Hypervolume of the region dominated by minimization points relative to ref in the frame
    y = -f, ref=(0,0): area of union of boxes [0, -f1] x [0, -f2] for points with f1,f2<0."""
    pts = sorted({(-a, -b) for a, b in points_min if a < ref[0] and b < ref[1]}, reverse=True)
    hv, prev_y = 0.0, 0.0
    for a, b in pts:                  # a descending
        if b > prev_y:
            hv += a * (b - prev_y)
            prev_y = b
    return hv

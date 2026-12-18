import numpy as np

# Hartmann-6: standard constants. Domain is the unit cube [0, 1]^6.
_ALPHA = np.array([1.0, 1.2, 3.0, 3.2])
_A = np.array([[10, 3, 17, 3.5, 1.7, 8],
               [0.05, 10, 17, 0.1, 8, 14],
               [3, 3.5, 1.7, 10, 17, 8],
               [17, 8, 0.05, 10, 0.1, 14]])
_P = 1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886],
                      [2329, 4135, 8307, 3736, 1004, 9991],
                      [2348, 1451, 3522, 2883, 3047, 6650],
                      [4047, 8828, 8732, 5743, 1091, 381]])

HARTMANN6_OPT_X = np.array([0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573])
HARTMANN6_OPT_F = -3.32237


def hartmann6(x):
    """Value to minimize at a point x of length 6 (each entry in [0, 1])."""
    x = np.asarray(x, dtype=float)
    inner = (_A * (x - _P) ** 2).sum(axis=1)
    return float(-(_ALPHA * np.exp(-inner)).sum())


def regret(value):
    """Simple regret: how far a value is above the known best value."""
    return value - HARTMANN6_OPT_F


def shift_for_seed(seed, opt=HARTMANN6_OPT_X):
    """Per-seed shift of the optimum: up to 0.25 in each dimension, kept inside [0, 1].

    ASSUMPTION: the paper only says 'up to a quarter of every dimension's range'.
    """
    rng = np.random.default_rng(10_000 + seed)
    low = np.maximum(-0.25, -opt)
    high = np.minimum(0.25, 1.0 - opt)
    return rng.uniform(low, high)


def hartmann6_shifted(x, shift):
    """Hartmann-6 with its optimum moved by `shift`. The best value is unchanged."""
    return hartmann6(np.asarray(x, dtype=float) - shift)


# ---- Registry of benchmark problems (all optimized on the unit cube) ----

def _branin_unit(u):
    x1 = -5.0 + 15.0 * u[0]
    x2 = 15.0 * u[1]
    b = 5.1 / (4 * np.pi ** 2)
    c = 5.0 / np.pi
    t = 1.0 / (8 * np.pi)
    return float((x2 - b * x1 ** 2 + c * x1 - 6.0) ** 2 + 10.0 * (1 - t) * np.cos(x1) + 10.0)


def _ackley_unit(u):
    x = -32.768 + 65.536 * np.asarray(u, dtype=float)
    return float(
        -20.0 * np.exp(-0.2 * np.sqrt(np.mean(x ** 2)))
        - np.exp(np.mean(np.cos(2 * np.pi * x)))
        + 20.0 + np.e
    )


PROBLEMS = {
    # ASSUMPTION: Branin has three optima; we use the one at (pi, 2.275).
    "branin": dict(dim=2, budget=50, f=_branin_unit,
                   opt_x=np.array([(np.pi + 5.0) / 15.0, 2.275 / 15.0]), opt_f=0.397887),
    "hartmann6": dict(dim=6, budget=100, f=hartmann6,
                      opt_x=HARTMANN6_OPT_X, opt_f=HARTMANN6_OPT_F),
    "ackley10": dict(dim=10, budget=150, f=_ackley_unit,
                     opt_x=np.full(10, 0.5), opt_f=0.0),
    "ackley20": dict(dim=20, budget=200, f=_ackley_unit,
                     opt_x=np.full(20, 0.5), opt_f=0.0),
}


def problem_shift(name, seed):
    """Per-seed shift of the optimum (ASSUMED rule: up to 0.25 per dimension, inside the cube)."""
    opt = PROBLEMS[name]["opt_x"]
    rng = np.random.default_rng(10_000 + seed)
    low = np.maximum(-0.25, -opt)
    high = np.minimum(0.25, 1.0 - opt)
    return rng.uniform(low, high)


def problem_value(name, u, shift):
    return PROBLEMS[name]["f"](np.asarray(u, dtype=float) - shift)


def problem_regret(name, value):
    return value - PROBLEMS[name]["opt_f"]


# ---- reaction yield (rebuilt from the paper's appendix A.2; widths ASSUMED) ----
import rxfun
for _n in rxfun.REACT:
    _f, _ym = rxfun.make(_n)
    PROBLEMS["rx_" + _n] = dict(dim=6, budget=40, f=(lambda u, _f=_f: -float(_f(u)[0])),
                                opt_x=np.zeros(6), opt_f=-float(_ym))
_orig_problem_shift = problem_shift


def problem_shift(name, seed):
    if name.startswith("rx_"):
        return np.zeros(6)
    return _orig_problem_shift(name, seed)


# ---- constrained Hartmann-6 and bi-objective GP samples (agent runs); values come from cbfun via the oracle ----
import cbfun as _cbfun
for _n, (_d, _b) in _cbfun.NAMES.items():
    PROBLEMS[_n] = dict(dim=_d, budget=_b, f=None, opt_x=np.zeros(_d), opt_f=0.0)
_orig_problem_shift2 = problem_shift


def problem_shift(name, seed):
    if name in _cbfun.NAMES:
        return None
    return _orig_problem_shift2(name, seed)

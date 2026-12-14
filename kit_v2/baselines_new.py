"""Random and scrambled-Sobol baselines on the new benchmarks, same functions/seeds as the lenz runs.
Usage: python baselines_new.py <cons|bo> <dim> <budget> <seeds comma sep> <dir with autopilotv2_*.json>"""
import glob, json, os, sys, warnings
import numpy as np
from scipy.stats import qmc
import bench_new as B
warnings.filterwarnings("ignore")

kind, dim, budget = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
seeds = [int(s) for s in sys.argv[4].split(",")]
lenzdir = sys.argv[5]
fstar = B.constrained_optimum()[0] if kind == "cons" else None


def curve_cons(X):
    best, out = None, []
    for x in X:
        if B.cons_c(x) <= 0:
            f = B.hartmann6(x)
            best = f if best is None else min(best, f)
        out.append(float("inf") if best is None else best - fstar)
    return out


def curve_bo(X, fn):
    pts, out = [], []
    for x in X:
        pts.append(fn(x))
        out.append(B.hv2d(pts))
    return out


def run(method, seed):
    if method == "sobol":
        X = qmc.Sobol(dim, scramble=True, seed=seed).random(budget)
    else:
        X = np.random.default_rng(777 + seed).random((budget, dim))
    return curve_cons(X) if kind == "cons" else curve_bo(X, B.GPPaths(dim, seed))


rows = {"lenz": [], "sobol": [], "random": []}
for s in seeds:
    pat = "autopilotv2_cons_hartmann6_seed%d.json" % s if kind == "cons" else "autopilotv2_gp_bo%d_seed%d.json" % (dim, s)
    p = os.path.join(lenzdir, pat)
    lz = json.load(open(p))["curve"] if os.path.exists(p) else None
    lz = None if lz is None else [float("inf") if v is None else v for v in lz]
    cs = {"lenz": lz, "sobol": run("sobol", s), "random": run("random", s)}
    for m, c in cs.items():
        rows[m].append(c)
    print("seed %d: " % s + "  ".join("%s=%s" % (m, "n/a" if c is None else "%.3f" % c[-1]) for m, c in cs.items()))
at = [min(19, budget - 1), min(49, budget - 1), budget - 1]
print("\nmedian over seeds (%s) at eval %s" % ("regret, lower is better" if kind == "cons" else "hypervolume, higher is better", [a + 1 for a in at]))
for m, cs in rows.items():
    cs = [c for c in cs if c is not None]
    if cs:
        print("%-7s n=%d  " % (m, len(cs)) + "  ".join("%.3f" % np.median([c[a] for c in cs]) for a in at))
json.dump({m: [c for c in cs if c is not None] for m, cs in rows.items()},
          open(os.path.join(lenzdir, "baselines_%s%d.json" % (kind, dim)), "w"))

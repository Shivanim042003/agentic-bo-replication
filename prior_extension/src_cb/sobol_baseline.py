import json, os, warnings
import numpy as np
from scipy.stats import qmc
from benchmarks import PROBLEMS, problem_shift, problem_value, problem_regret

warnings.filterwarnings("ignore")
RES = os.path.expanduser("~/abo_replication/results")

def sobol(name, seed, budget=None):
    dim = PROBLEMS[name]["dim"]
    budget = budget or PROBLEMS[name]["budget"]
    shift = problem_shift(name, seed)
    pts = qmc.Sobol(d=dim, scramble=True, seed=seed).random(budget)
    best, curve = np.inf, []
    for x in pts:
        best = min(best, problem_value(name, x, shift))
        curve.append(float(problem_regret(name, best)))
    return curve

if __name__ == "__main__":
    for name in ["branin", "hartmann6", "ackley10", "ackley20"]:
        finals = []
        for seed in range(10):
            curve = sobol(name, seed)
            json.dump({"curve": curve, "n_eval": len(curve)}, open(f"{RES}/sobol_{name}_seed{seed}.json", "w"))
            finals.append(curve[-1])
        q = np.percentile(finals, [25, 50, 75])
        print(f"{name:10s} Sobol n=10 median={q[1]:.4f} IQR={q[0]:.4f}-{q[2]:.4f}")

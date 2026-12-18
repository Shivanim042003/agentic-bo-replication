import numpy as np
from benchmarks import PROBLEMS, problem_shift, problem_value, problem_regret


def random_search(name, seed, budget=None):
    """Random search on a named problem. Returns best regret so far after each trial."""
    dim = PROBLEMS[name]["dim"]
    budget = budget or PROBLEMS[name]["budget"]
    shift = problem_shift(name, seed)
    rng = np.random.default_rng(seed)
    best = np.inf
    curve = []
    for _ in range(budget):
        x = rng.random(dim)
        best = min(best, problem_value(name, x, shift))
        curve.append(problem_regret(name, best))
    return curve

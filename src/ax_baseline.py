import numpy as np
import torch
from ax import Client, RangeParameterConfig
from benchmarks import PROBLEMS, problem_shift, problem_value, problem_regret


def ax_bo(name, seed, budget=None, n_init=5):
    """Ax Bayesian optimization on a named problem. Returns best regret per trial."""
    dim = PROBLEMS[name]["dim"]
    budget = budget or PROBLEMS[name]["budget"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    shift = problem_shift(name, seed)
    client = Client()
    client.configure_experiment(
        parameters=[
            RangeParameterConfig(name=f"x{i}", bounds=(0.0, 1.0), parameter_type="float")
            for i in range(dim)
        ]
    )
    client.configure_optimization(objective="-f")  # leading minus = minimize
    client.configure_generation_strategy(
        method="fast",
        initialization_budget=n_init,
        initialization_random_seed=seed,
        initialize_with_center=False,
    )
    best = np.inf
    curve = []
    for _ in range(budget):
        trials = client.get_next_trials(max_trials=1)
        for idx, params in trials.items():
            x = np.array([params[f"x{i}"] for i in range(dim)])
            value = problem_value(name, x, shift)
            client.complete_trial(trial_index=idx, raw_data={"f": value})
            best = min(best, value)
            curve.append(problem_regret(name, best))
    return curve

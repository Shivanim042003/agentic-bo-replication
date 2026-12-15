"""Ax (default generation strategy, outcome constraint c <= 0) on the constrained Hartmann-6 stand-in.
Same function, ASSUMED constraint and regret definition as the lenz runs (bench_new.py).
Usage: python ax_cons.py <seed> [budget] [outdir]   -> ax_cons_hartmann6_seed<k>.json"""
import json, logging, os, sys, warnings
warnings.filterwarnings("ignore")
logging.getLogger("ax").setLevel(logging.WARNING)
import bench_new as B
from ax import Client, RangeParameterConfig
logging.disable(logging.INFO)

seed = int(sys.argv[1])
budget = int(sys.argv[2]) if len(sys.argv) > 2 else 100
outdir = sys.argv[3] if len(sys.argv) > 3 else "."
os.makedirs(outdir, exist_ok=True)
fstar = B.constrained_optimum()[0]
client = Client(random_seed=seed)
client.configure_experiment(parameters=[
    RangeParameterConfig(name=f"x{i}", parameter_type="float", bounds=(0.0, 1.0)) for i in range(6)])
client.configure_optimization(objective="-f", outcome_constraints=["c <= 0"])   # minimize f subject to c <= 0
best, curve, n_feas = None, [], 0
for _ in range(budget):
    for idx, params in client.get_next_trials(max_trials=1).items():
        x = [params[f"x{i}"] for i in range(6)]
        f, c = B.hartmann6(x), B.cons_c(x)
        client.complete_trial(trial_index=idx, raw_data={"f": f, "c": c})
        if c <= 0:
            n_feas += 1
            best = f if best is None else min(best, f)
        curve.append(float("inf") if best is None else best - fstar)
res = dict(problem="ax_cons_hartmann6", seed=seed, curve=curve, n_eval=budget, n_feasible=n_feas, f_star=fstar)
with open(os.path.join(outdir, f"ax_cons_hartmann6_seed{seed}.json"), "w") as fh:
    json.dump(res, fh)
print(res["problem"], seed, "final", curve[-1], "feasible", n_feas)

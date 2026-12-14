"""Ax (default generation strategy) on the bi-objective GP-path benchmark, same functions/seeds as the lenz runs.
Usage: python ax_bo.py <dim> <budget> <seed> [outdir]   -> writes ax_gp_bo<dim>_seed<k>.json (best-so-far hypervolume curve)"""
import json, logging, os, sys, warnings
warnings.filterwarnings("ignore")
logging.getLogger("ax").setLevel(logging.WARNING)
import bench_new as B
from ax import Client, RangeParameterConfig
logging.disable(logging.INFO)

dim, budget, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
outdir = sys.argv[4] if len(sys.argv) > 4 else "."
os.makedirs(outdir, exist_ok=True)
fn = B.GPPaths(dim, seed)
client = Client(random_seed=seed)
client.configure_experiment(parameters=[
    RangeParameterConfig(name=f"x{i}", parameter_type="float", bounds=(0.0, 1.0)) for i in range(dim)])
client.configure_optimization(objective="-f1, -f2")        # Ax maximizes: minimize both f1 and f2
pts, curve = [], []
for _ in range(budget):
    trials = client.get_next_trials(max_trials=1)
    for idx, params in trials.items():
        f1, f2 = fn([params[f"x{i}"] for i in range(dim)])
        client.complete_trial(trial_index=idx, raw_data={"f1": f1, "f2": f2})
        pts.append((f1, f2))
        curve.append(B.hv2d(pts))
res = dict(problem=f"ax_gp_bo{dim}", seed=seed, curve=curve, n_eval=budget)
with open(os.path.join(outdir, f"ax_gp_bo{dim}_seed{seed}.json"), "w") as f:
    json.dump(res, f)
print(res["problem"], seed, "final", curve[-1])

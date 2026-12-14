"""Autopilot (no LLM) driver for lenz_v2 on the new benchmarks. Usage:
   python run_autopilot_new.py <cons_hartmann6|gp_bo> <seed> [dim] [budget] [outdir]
Calls the lenz_v2b.py CLI through subprocess (suggest/submit/observe), computes regret / hypervolume
from the benchmark itself, saves results/<name>_seed<k>.json with the best-so-far curve."""
import json, os, subprocess, sys, time
import numpy as np
import bench_new as B

HERE = os.path.dirname(os.path.abspath(__file__))
LENZ = os.path.join(HERE, "lenz_v2b.py")


def cli(state, env, *args):
    r = subprocess.run([sys.executable, LENZ, *args, "--state", state], capture_output=True, text=True, env=env)
    line = [l for l in r.stdout.splitlines() if l.startswith("{")][-1]
    j = json.loads(line)
    if not j["ok"]:
        raise RuntimeError(j["error"])
    return j["result"]


def main():
    problem, seed = sys.argv[1], int(sys.argv[2])
    dim = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    budget = int(sys.argv[4]) if len(sys.argv) > 4 else 100
    outdir = sys.argv[5] if len(sys.argv) > 5 else "."
    os.makedirs(outdir, exist_ok=True)
    env = dict(os.environ, LENZ_SEED=str(100 * seed))
    state = os.path.join(outdir, f"state_{problem}_{dim}_{seed}.json")
    if os.path.exists(state):
        os.remove(state)
    if problem == "cons_hartmann6":
        dim = 6
        names = [f"x{i}" for i in range(dim)]
        space = {k: {"kind": "range", "lower": 0.0, "upper": 1.0} for k in names}
        fstar = B.constrained_optimum()[0]
        cli(state, env, "create", "--space", json.dumps(space), "--objectives", json.dumps({"f": "minimize"}),
            "--constraints", json.dumps([{"metric": "c", "upper": 0.0}]))
        best, curve, nfeas = None, [], 0
        for i in range(budget):
            r = cli(state, env, "suggest")
            cfg = r["candidates"][0]["config"]
            x = [cfg[k] for k in names]
            f, c = B.hartmann6(x), B.cons_c(x)
            cli(state, env, "submit", "--config", json.dumps(cfg))
            cli(state, env, "observe", "--config", json.dumps(cfg), "--metrics", json.dumps({"f": f, "c": c}))
            if c <= 0:
                nfeas += 1
                best = f if best is None else min(best, f)
            curve.append(None if best is None else best - fstar)
        res = dict(problem=problem, seed=seed, curve=curve, n_eval=budget, n_feasible=nfeas, f_star=fstar)
    else:                                  # gp_bo: bi-objective GP sample paths
        names = [f"x{i}" for i in range(dim)]
        space = {k: {"kind": "range", "lower": 0.0, "upper": 1.0} for k in names}
        fn = B.GPPaths(dim, seed)
        cli(state, env, "create", "--space", json.dumps(space),
            "--objectives", json.dumps({"f1": "minimize", "f2": "minimize"}))
        pts, curve = [], []
        for i in range(budget):
            r = cli(state, env, "suggest")
            cfg = r["candidates"][0]["config"]
            f1, f2 = fn([cfg[k] for k in names])
            cli(state, env, "submit", "--config", json.dumps(cfg))
            cli(state, env, "observe", "--config", json.dumps(cfg), "--metrics", json.dumps({"f1": f1, "f2": f2}))
            pts.append((f1, f2))
            curve.append(B.hv2d(pts))
        res = dict(problem=f"gp_bo{dim}", seed=seed, curve=curve, n_eval=budget)
    name = res["problem"]
    with open(os.path.join(outdir, f"autopilotv2_{name}_seed{seed}.json"), "w") as f:
        json.dump(res, f)
    print(name, seed, "final", res["curve"][-1])


if __name__ == "__main__":
    main()

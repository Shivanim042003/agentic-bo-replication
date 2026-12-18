import sys
import os
import json
import time
import subprocess

SRC = "/users/1/mahad082/abo_replication/src_prior"
sys.path.insert(0, SRC)
from benchmarks import PROBLEMS, problem_shift, problem_value, problem_regret

name = sys.argv[1]
seed = int(sys.argv[2])
dim = PROBLEMS[name]["dim"]
budget = PROBLEMS[name]["budget"]
shift = problem_shift(name, seed)
names = [f"x{i}" for i in range(dim)]

workdir = f"/users/1/mahad082/abo_replication/scratch_prior/lenz_{name}_seed{seed}"
os.makedirs(workdir, exist_ok=True)
env = dict(os.environ, LENZ_STATE=os.path.join(workdir, "state.json"),
           OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")


def lenz(*args):
    r = subprocess.run([sys.executable, os.path.join(SRC, "lenz.py"), *args],
                       capture_output=True, text=True, env=env)
    msg = json.loads(r.stdout.strip().splitlines()[-1])
    if not msg["ok"]:
        raise RuntimeError(msg)
    return msg["result"]


track = {"best": float("inf"), "curve": []}


def evaluate(cfg):
    value = problem_value(name, [cfg[n] for n in names], shift)
    lenz("observe", "--config", json.dumps(cfg), "--metrics", json.dumps({"f": value}))
    track["best"] = min(track["best"], value)
    track["curve"].append(problem_regret(name, track["best"]))


start = time.time()
lenz("create", "--space", json.dumps({n: [0.0, 1.0] for n in names}),
     "--objectives", json.dumps({"f": "min"}), "--force")
for cfg in lenz("suggest", "--q", "5", "--seed", str(seed))["candidates"]:
    evaluate(cfg)
while len(track["curve"]) < budget:
    cfg = lenz("suggest", "--q", "1", "--seed", str(seed + len(track["curve"])))["candidates"][0]
    evaluate(cfg)

out = f"/users/1/mahad082/abo_replication/results_prior/lenz_{name}_seed{seed}.json"
with open(out, "w") as f:
    json.dump({"problem": name, "seed": seed, "curve": track["curve"],
               "seconds": time.time() - start}, f)
print(name, "seed", seed, "final regret", track["curve"][-1], "saved to", out)

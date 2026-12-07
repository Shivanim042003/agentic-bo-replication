import sys
import json
import glob
import numpy as np

sys.path.insert(0, "/users/1/mahad082/abo_replication/src")
from random_search import random_search

name = sys.argv[1]
R = "/users/1/mahad082/abo_replication/results/"
ax_pat = R + ("ax_seed?.json" if name == "hartmann6" else f"ax_{name}_seed?.json")
PAPER = {  # approximate Table 3 medians (hard to read)
    "branin": {"Sobol": 1.2241, "Ax": 0.0006, "Sara-Opus4.8": 0.0020, "Sara-GPT5.5": 0.0000},
    "hartmann6": {"Ax": 0.0116, "Sara-Opus4.8": 0.0114, "Sara-GPT5.5": 0.0038},
    "ackley10": {"Sobol": 19.3208, "Ax": 4.3349, "Sara-Opus4.8": 4.0033, "Sara-GPT5.5": 3.5395},
}


def final(pattern):
    return [json.load(open(p))["curve"][-1] for p in sorted(glob.glob(pattern))]


def show(label, v):
    if not v:
        return
    v = np.array(v)
    print(f"{label:22s} n={len(v):2d} median={np.median(v):.4f} "
          f"IQR={np.percentile(v, 25):.4f}-{np.percentile(v, 75):.4f} "
          f"below0.01={int((v < 0.01).sum())}/{len(v)}")


print("==", name, "==")
show("random (ours)", [random_search(name, s)[-1] for s in range(10)])
show("Ax (ours)", final(ax_pat))
show("lenz autopilot", final(R + f"lenz_{name}_seed?.json"))
show("agent minimal tools", final(R + f"agent_{name}_seed?.json"))
show("agent + review prompt", final(R + f"agentrev2_{name}_seed?.json"))
show("agent full, no review", final(R + f"agentfull_{name}_seed?.json"))
print("paper medians (approx):", PAPER.get(name, {}))

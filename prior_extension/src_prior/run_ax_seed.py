import sys
import json
import time

sys.path.insert(0, "/users/1/mahad082/abo_replication/src")
from ax_baseline import ax_bo

name = sys.argv[1]
seed = int(sys.argv[2])
start = time.time()
curve = ax_bo(name, seed)
out = f"/users/1/mahad082/abo_replication/results/ax_{name}_seed{seed}.json"
with open(out, "w") as f:
    json.dump({"problem": name, "seed": seed, "curve": curve,
               "seconds": time.time() - start}, f)
print(name, "seed", seed, "final regret", curve[-1], "saved to", out)

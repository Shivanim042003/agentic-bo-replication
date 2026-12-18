import sys
import json
import glob
import numpy as np

sys.path.insert(0, "/users/1/mahad082/abo_replication/src")
from random_search import random_search

name = sys.argv[1]
results = "/users/1/mahad082/abo_replication/results/"
# The earlier Hartmann-6 files were saved as ax_seedN.json
pattern = results + ("ax_seed?.json" if name == "hartmann6" else f"ax_{name}_seed*.json")
ax = [json.load(open(p))["curve"][-1] for p in sorted(glob.glob(pattern))]
rs = [random_search(name, s)[-1] for s in range(10)]


def show(label, values):
    v = np.array(values)
    print(f"{label:7s} n={len(v)} median={np.median(v):.4f} "
          f"IQR={np.percentile(v, 25):.4f}-{np.percentile(v, 75):.4f} "
          f"below0.01={int((v < 0.01).sum())}/{len(v)}")


print(name)
show("random", rs)
show("ax", ax)
lz = [json.load(open(p))["curve"][-1]
      for p in sorted(glob.glob(results + f"lenz_{name}_seed*.json"))]
if lz:
    show("lenz", lz)

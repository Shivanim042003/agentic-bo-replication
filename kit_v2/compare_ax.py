"""Add Ax to the bi-objective comparison. Usage: python compare_ax.py <dim> <budget> <dir with baselines_bo<dim>.json and ax_gp_bo<dim>_seed*.json>"""
import glob, json, os, sys
import numpy as np
dim, budget, d = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
rows = json.load(open(os.path.join(d, "baselines_bo%d.json" % dim)))
ax = {}
for f in sorted(glob.glob(os.path.join(d, "ax_gp_bo%d_seed*.json" % dim))):
    r = json.load(open(f))
    ax[r["seed"]] = r["curve"]
rows["ax"] = [ax[k] for k in sorted(ax)]
at = [min(19, budget - 1), min(49, budget - 1), budget - 1]
print("bi-objective %d-D, median hypervolume (higher is better) at eval %s" % (dim, [a + 1 for a in at]))
for m in ("lenz", "ax", "sobol", "random"):
    cs = rows.get(m, [])
    if cs:
        print("%-7s n=%2d  " % (m, len(cs)) + "  ".join("%.3f" % np.median([c[a] for c in cs]) for a in at))
print("ax seeds present:", sorted(ax))

"""Add Ax to the constrained Hartmann-6 comparison. Usage: python compare_ax_cons.py <dir with baselines_cons6.json and ax_cons_hartmann6_seed*.json>"""
import glob, json, os, sys
import numpy as np
d = sys.argv[1]
rows = json.load(open(os.path.join(d, "baselines_cons6.json")))
ax, nf = {}, {}
for f in sorted(glob.glob(os.path.join(d, "ax_cons_hartmann6_seed*.json"))):
    r = json.load(open(f))
    ax[r["seed"]] = r["curve"]
    nf[r["seed"]] = r["n_feasible"]
rows["ax"] = [ax[k] for k in sorted(ax)]
at = [19, 49, 99]
print("constrained Hartmann-6 (assumed constraint), median regret (lower is better) at eval [20, 50, 100]")
for m in ("lenz", "ax", "sobol", "random"):
    cs = rows.get(m, [])
    if cs:
        print("%-7s n=%2d  " % (m, len(cs)) + "  ".join("%.3f" % np.median([c[a] for c in cs]) for a in at))
print("ax final regret per seed:", {k: round(v[-1], 3) for k, v in sorted(ax.items())})
print("ax feasible points per seed:", dict(sorted(nf.items())))

import sys
import json
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE = "/users/1/mahad082/abo_replication"
sys.path.insert(0, BASE + "/src")
from benchmarks import PROBLEMS
from random_search import random_search

R = BASE + "/results/"
PROBS = ["branin", "hartmann6", "ackley10"]
TITLES = {"branin": "Branin (2-D, 50 evals)", "hartmann6": "Hartmann-6 (6-D, 100 evals)",
          "ackley10": "Ackley-10 (10-D, 150 evals)"}
PAPER = {"branin": (0.0006, 0.0020), "hartmann6": (0.0116, 0.0114),
         "ackley10": (4.3349, 4.0033)}  # (Ax, Sara-Opus 4.8), approximate Table 3
METHODS = [
    ("random", "Random search", "#666666", ":", 1.6),
    ("ax", "Ax", "#257de0", "-", 2.0),
    ("lenz", "lenz autopilot (no LLM)", "#f47230", "--", 2.0),
    ("agent", "Agent, minimal prompt", "#f2a600", "-.", 2.0),
    ("agentrev2", "Agent, review prompt", "#00b894", "-", 2.6),
]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def load(name, key, budget):
    if key == "random":
        curves = [random_search(name, s) for s in range(10)]
    else:
        pats = {"ax": R + ("ax_seed?.json" if name == "hartmann6" else f"ax_{name}_seed?.json"),
                "lenz": R + f"lenz_{name}_seed?.json",
                "agent": R + f"agent_{name}_seed?.json",
                "agentrev2": R + f"agentrev2_{name}_seed?.json"}
        curves = [json.load(open(p))["curve"] for p in sorted(glob.glob(pats[key]))]
    out = []
    for c in curves:
        c = list(c)[:budget]
        c += [c[-1]] * (budget - len(c))
        out.append(c)
    return np.minimum.accumulate(np.array(out), axis=1) if out else np.zeros((0, budget))


plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), facecolor="white")
rows = ["| Problem | Method | Seeds | Median | IQR (25-75%) | Seeds < 0.01 |", "|---|---|---|---|---|---|"]
floor = 1e-5
for ax, name in zip(axes, PROBS):
    budget = PROBLEMS[name]["budget"]
    x = np.arange(1, budget + 1)
    ax.set_facecolor("white")
    for key, label, color, ls, lw in METHODS:
        A = load(name, key, budget)
        if A.shape[0] == 0:
            continue
        med, q1, q3 = np.median(A, 0), np.percentile(A, 25, 0), np.percentile(A, 75, 0)
        ax.fill_between(x, np.maximum(q1, floor), np.maximum(q3, floor), color=color, alpha=0.12, lw=0)
        ax.plot(x, np.maximum(med, floor), color=color, ls=ls, lw=lw)
        fin = A[:, -1]
        solved = f"{int((fin < 0.01).sum())}/{len(fin)}" if name != "ackley10" else "-"
        rows.append(f"| {name} | {label} | {len(fin)} | {np.median(fin):.4g} | "
                    f"{np.percentile(fin, 25):.4g} - {np.percentile(fin, 75):.4g} | {solved} |")
    pax, psara = PAPER[name]
    ax.scatter([budget], [pax], marker="x", color=INK, s=50, zorder=6, linewidths=1.6)
    ax.scatter([budget], [psara], marker="D", facecolor="none", edgecolor=INK, s=42, zorder=6, linewidths=1.4)
    ax.set_yscale("log")
    ax.set_title(TITLES[name], loc="left", fontsize=11.5, color=INK, pad=10)
    ax.set_xlabel("Evaluations")
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
axes[0].set_ylabel("Simple regret (median, log scale; band = 25-75%)")
handles = [Line2D([0], [0], color=c, ls=ls, lw=lw, label=lab) for _, lab, c, ls, lw in METHODS]
handles += [Line2D([0], [0], marker="x", color=INK, ls="", label="Paper: Ax (final median)"),
            Line2D([0], [0], marker="D", markerfacecolor="none", markeredgecolor=INK, color=INK,
                   ls="", label="Paper: Sara, Opus 4.8 (final median)")]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9.5, labelcolor=INK2)
fig.tight_layout(rect=(0, 0.12, 1, 1))
fig.savefig(R + "final_comparison.png", dpi=200, facecolor="white")
open(R + "final_table.md", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
print("saved final_comparison.png and final_table.md")

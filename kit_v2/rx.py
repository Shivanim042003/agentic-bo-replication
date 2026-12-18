"""Reaction-yield family, rebuilt from the paper's appendix A.2 (eqs A.2-A.7, Table 5). Four methods, no LLM.
Usage: python rx.py <lenz|ax|sobol|random> <suzuki|heck|buchwald|grignard> <seed> [outdir]  (budget 40)
ASSUMED (not in the paper): all widths sT, sP, sc, t0, tau, spH, sw, beta, sint. The width scale SCALE was fitted per
reaction so that our Sobol-40 median regret matches the paper's Table 3 Sobol value (n=300 scrambled Sobol sets).
Results are regret = ymax - best yield so far."""
import json, os, subprocess, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
LO = np.array([0, 1, 0.1, 1, 6, 0.0]); HI = np.array([150, 10, 10, 180, 13, 1.0])
REACT = {"suzuki": (95, 70, 1.5, 3.5, 9.5, 0.45), "heck": (88, 120, 1.5, 2.0, 9.0, 0.10),
         "buchwald": (92, 100, 1.5, 1.5, 11.5, 0.03), "grignard": (80, 5, 1.5, 0.5, 8.0, 0.00)}
BASE = dict(sT_lo=15., sT_hi=10., sP=3., sc_lo=2., sc_hi=3., spH=1.5, sw=0.2, sint=0.15)
T0, TAU, BETA = 5.0, 40.0, 0.002
SCALE = {"suzuki": 1.427, "heck": 1.376, "buchwald": 1.178, "grignard": 1.279}
BUDGET = 40
HERE = os.path.dirname(os.path.abspath(__file__))


def make(name):
    ym, mT, mP, mc, mpH, mw = REACT[name]
    b = {k: v * SCALE[name] for k, v in BASE.items()}

    def f(u):
        u = np.atleast_2d(np.asarray(u, float)); x = LO + u * (HI - LO)
        T, P, c, t, pH, w = x.T
        sT = np.where(T < mT, b["sT_lo"], b["sT_hi"]); sc = np.where(c < mc, b["sc_lo"], b["sc_hi"])
        fT = np.exp(-.5 * ((T - mT) / sT) ** 2); fc = np.exp(-.5 * ((c - mc) / sc) ** 2)
        ft = (1 - np.exp(-np.maximum(t - T0, 0) / TAU)) / (1 - np.exp(-(180 - T0) / TAU))
        fP = np.exp(-.5 * ((P - mP) / b["sP"]) ** 2); fpH = np.exp(-.5 * ((pH - mpH) / b["spH"]) ** 2)
        fw = np.exp(-.5 * ((w - mw) / b["sw"]) ** 2)
        fint = np.exp(-.5 * ((w - mw + BETA * (T - mT)) / b["sint"]) ** 2)
        return ym * fT * fP * fc * ft * fpH * fw * fint
    return f, ym


def main():
    method, name, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    outdir = sys.argv[4] if len(sys.argv) > 4 else "."
    os.makedirs(outdir, exist_ok=True)
    f, ym = make(name)
    val = lambda u: float(f(u)[0])
    ys = []
    if method == "sobol":
        from scipy.stats import qmc
        ys = [val(u) for u in qmc.Sobol(6, scramble=True, seed=seed).random(BUDGET)]
    elif method == "random":
        ys = [val(u) for u in np.random.default_rng(seed).random((BUDGET, 6))]
    elif method == "ax":
        import logging
        from ax import Client, RangeParameterConfig
        logging.disable(logging.INFO)
        cl = Client(random_seed=seed)
        cl.configure_experiment(parameters=[RangeParameterConfig(name=f"x{i}", parameter_type="float", bounds=(0.0, 1.0)) for i in range(6)])
        cl.configure_optimization(objective="y")
        for _ in range(BUDGET):
            for idx, p in cl.get_next_trials(max_trials=1).items():
                y = val([p[f"x{i}"] for i in range(6)]); ys.append(y)
                cl.complete_trial(trial_index=idx, raw_data={"y": y})
    elif method == "lenz":
        state = os.path.join(outdir, f"state_rx_{name}_{seed}.json")
        if os.path.exists(state): os.remove(state)
        env = dict(os.environ, LENZ_SEED=str(100 * seed))
        names = [f"x{i}" for i in range(6)]
        def cli(*a):
            r = subprocess.run([sys.executable, os.path.join(HERE, "lenz_v3.py"), *a, "--state", state], capture_output=True, text=True, env=env)
            j = json.loads([l for l in r.stdout.splitlines() if l.startswith("{")][-1])
            if not j["ok"]: raise RuntimeError(j["error"])
            return j["result"]
        cli("create", "--space", json.dumps({k: {"kind": "range", "lower": 0.0, "upper": 1.0} for k in names}),
            "--objectives", json.dumps({"f": "minimize"}))
        for _ in range(BUDGET):
            cfg = cli("suggest")["candidates"][0]["config"]
            y = val([cfg[k] for k in names]); ys.append(y)
            cli("submit", "--config", json.dumps(cfg))
            cli("observe", "--config", json.dumps(cfg), "--metrics", json.dumps({"f": -y}))
    else:
        sys.exit("unknown method")
    best = np.maximum.accumulate(ys)
    curve = [float(ym - b) for b in best]
    with open(os.path.join(outdir, f"rx_{method}_{name}_seed{seed}.json"), "w") as fh:
        json.dump(dict(method=method, reaction=name, seed=seed, curve=curve, n_eval=len(ys)), fh)
    print(method, name, seed, "final regret %.3f" % curve[-1])


if __name__ == "__main__":
    main()

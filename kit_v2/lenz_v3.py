"""lenz (paper-style CLI): BoTorch backend driven through shell commands.

Every command takes --state PATH (default $LENZ_STATE or ./state.json), prints exactly one
JSON line {"ok","command","result"|"error"}.  Single-objective BO is fully supported.
v2: constrained suggest (feasibility phase, then constrained log-EI) and multi-objective
suggest (qLogNEHVI / qLogEHVI) are implemented; Sobol warm-up of n_init = dimension points
(seed LENZ_SEED or 42); optimizer 20 restarts / 1024 raw samples.
v2b: if the acquisition optimizer fails in a multi-objective/constrained step, retry once with the
lengthscales bounded below by 0.05, then fall back to a Sobol point; each fallback is logged
to <state>.fallbacks. Steps that succeed are unchanged.

Written independently for this replication. The design (GP, acquisition choices, defaults) follows the
publicly released reference implementation, facebookresearch/sara (Meta Platforms, Inc.; CC BY-NC 4.0),
which we read only as a reference; no code was copied. Reference-point inference and some details
are our own choices.
"""
import argparse
import json
import math
import os
import sys
import time
import warnings

DEFAULT_STATE = os.environ.get("LENZ_STATE", "./state.json")
MIN_WORDS = ("min", "minimize")
MAX_WORDS = ("max", "maximize")


class LenzError(Exception):
    pass


def out(command, result=None, ok=True, error=None):
    env = {"ok": ok, "command": command}
    if ok:
        env["result"] = result
    else:
        env["error"] = error
    print(json.dumps(env))
    sys.exit(0 if ok else 1)


def load(path):
    if not os.path.exists(path):
        raise LenzError(f"state file {path} does not exist; run create first")
    with open(path) as f:
        return json.load(f)


def save(path, s):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(s, f, indent=1)
    os.replace(tmp, path)


# ---------------------------------------------------------------- space handling
def check_space(space):
    if not isinstance(space, dict) or not space:
        raise LenzError("--space must be a non-empty JSON object")
    for k, sp in space.items():
        if not isinstance(sp, dict) or "kind" not in sp:
            raise LenzError(f"space entry '{k}' must be an object with a 'kind'")
        if sp["kind"] == "range":
            if "lower" not in sp or "upper" not in sp:
                raise LenzError(f"range '{k}' needs lower and upper")
            if not sp["lower"] < sp["upper"]:
                raise LenzError(f"range '{k}' needs lower < upper")
            if sp.get("log_scale") and sp["lower"] <= 0:
                raise LenzError(f"log_scale range '{k}' needs lower > 0")
            if sp.get("type", "float") not in ("float", "int"):
                raise LenzError(f"range '{k}' type must be float or int")
        elif sp["kind"] == "choice":
            if not sp.get("values"):
                raise LenzError(f"choice '{k}' needs non-empty values")
        else:
            raise LenzError(f"space entry '{k}': kind must be range or choice")


def to_unit(sp, v):
    if sp["kind"] == "choice":
        n = len(sp["values"])
        i = sp["values"].index(v)
        return i / (n - 1) if n > 1 else 0.0
    lo, hi = float(sp["lower"]), float(sp["upper"])
    if sp.get("log_scale"):
        return (math.log(float(v)) - math.log(lo)) / (math.log(hi) - math.log(lo))
    return (float(v) - lo) / (hi - lo)


def from_unit(sp, u):
    u = min(1.0, max(0.0, float(u)))
    if sp["kind"] == "choice":
        n = len(sp["values"])
        return sp["values"][int(round(u * (n - 1)))] if n > 1 else sp["values"][0]
    lo, hi = float(sp["lower"]), float(sp["upper"])
    if sp.get("log_scale"):
        x = math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
    else:
        x = lo + u * (hi - lo)
    step = sp.get("step")
    if sp.get("type") == "int":
        st = int(step) if step else 1
        x = lo + round((x - lo) / st) * st
        return int(min(hi, max(lo, x)))
    if step:
        x = lo + round((x - lo) / float(step)) * float(step)
    return round(min(hi, max(lo, x)), 6)


def validate_config(s, config):
    space = s["space"]
    if not isinstance(config, dict):
        raise LenzError("config must be a JSON object")
    missing = [k for k in space if k not in config]
    extra = [k for k in config if k not in space]
    if missing:
        raise LenzError(f"config is missing parameters: {missing}")
    if extra:
        raise LenzError(f"config has unknown parameters: {extra}")
    for k, sp in space.items():
        v = config[k]
        if sp["kind"] == "choice":
            if v not in sp["values"]:
                raise LenzError(f"{k}={v!r} is not one of {sp['values']}")
        else:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise LenzError(f"{k} must be a number")
            if not (float(sp["lower"]) - 1e-12 <= float(v) <= float(sp["upper"]) + 1e-12):
                raise LenzError(f"{k}={v} is outside [{sp['lower']}, {sp['upper']}]")


def same_config(s, c1, c2):
    for k, sp in s["space"].items():
        a, b = c1[k], c2[k]
        if sp["kind"] == "choice":
            if a != b:
                return False
        elif abs(float(a) - float(b)) > 1e-6 * max(1.0, abs(float(a))):
            return False
    return True


def objectives(s):
    return {k: ("min" if v in MIN_WORDS else "max") for k, v in s["objectives"].items()}


def single_obj(s):
    ob = objectives(s)
    if len(ob) != 1:
        raise LenzError("this command needs a single-objective problem")
    return next(iter(ob.items()))


def observed(s):
    return [t for t in s["trials"] if t["status"] == "observed"]


def in_flight(s):
    return [t for t in s["trials"] if t["status"] == "in_flight"]


def feasible(s, t):
    for c in s.get("constraints", []):
        v = t["metrics"].get(c["metric"])
        if v is None:
            return False
        if "upper" in c and v > c["upper"]:
            return False
        if "lower" in c and v < c["lower"]:
            return False
    return True


def active_bounds_unit(s):
    """Persistent search region in unit coordinates of the ORIGINAL domain."""
    names = list(s["space"])
    lo = [0.0] * len(names)
    hi = [1.0] * len(names)
    for i, k in enumerate(names):
        b = s.get("bounds", {}).get(k)
        if b is not None:
            sp = s["space"][k]
            lo[i] = max(0.0, min(1.0, to_unit(sp, b[0])))
            hi[i] = max(0.0, min(1.0, to_unit(sp, b[1])))
    return lo, hi


def metric_values(s, t):
    return {k: t["metrics"][k] for k in s["objectives"] if k in t["metrics"]}


def best_trial(s, only_in_bounds=False):
    name, d = single_obj(s)
    pool = [t for t in observed(s) if feasible(s, t) and name in t["metrics"]]
    if only_in_bounds:
        lo, hi = active_bounds_unit(s)
        names = list(s["space"])
        keep = []
        for t in pool:
            u = [to_unit(s["space"][k], t["config"][k]) for k in names]
            if all(lo[i] - 1e-9 <= u[i] <= hi[i] + 1e-9 for i in range(len(names))):
                keep.append(t)
        pool = keep
    if not pool:
        return None
    pick = min if d == "min" else max
    return pick(pool, key=lambda t: t["metrics"][name])


# ---------------------------------------------------------------- simple commands
def cmd_create(a):
    if os.path.exists(a.state) and not a.force:
        raise LenzError(f"{a.state} already exists; use --force to overwrite")
    space = json.loads(a.space)
    check_space(space)
    objs = json.loads(a.objectives)
    if not objs or not all(v in MIN_WORDS + MAX_WORDS for v in objs.values()):
        raise LenzError("--objectives must map metric names to 'minimize' or 'maximize'")
    cons = json.loads(a.constraints)
    s = {"space": space, "objectives": objs, "constraints": cons, "acqf": a.acqf,
         "bounds": {}, "trials": [], "created": time.time()}
    save(a.state, s)
    out("create", {"state": a.state, "space": space, "objectives": objs,
                   "constraints": cons, "acqf": a.acqf, "n_params": len(space)})


def cmd_status(a):
    s = load(a.state)
    lo_hi = s.get("bounds", {})
    out("status", {"n_trials": len(s["trials"]), "n_observed": len(observed(s)),
                   "n_in_flight": len(in_flight(s)),
                   "in_flight": [t["config"] for t in in_flight(s)],
                   "n_params": len(s["space"]), "objectives": s["objectives"],
                   "constraints": s.get("constraints", []), "acqf": s["acqf"],
                   "active_bounds": lo_hi})


def _metrics_ok(s, metrics):
    for name in s["objectives"]:
        if name not in metrics:
            raise LenzError(f"metrics must include objective '{name}'")
    for c in s.get("constraints", []):
        if c["metric"] not in metrics:
            raise LenzError(f"metrics must include constraint metric '{c['metric']}'")


def cmd_submit(a):
    s = load(a.state)
    config = json.loads(a.config)
    validate_config(s, config)
    metrics = json.loads(a.metrics) if a.metrics else None
    match = next((t for t in in_flight(s) if same_config(s, t["config"], config)), None)
    if metrics is None:
        if match is not None:
            raise LenzError("this config is already in flight; observe it instead")
        t = {"id": len(s["trials"]), "config": config, "metrics": None,
             "status": "in_flight", "t": time.time()}
        s["trials"].append(t)
        save(a.state, s)
        out("submit", {"trial_id": t["id"], "status": "in_flight"})
    _metrics_ok(s, metrics)
    if match is not None:
        match["metrics"], match["status"] = metrics, "observed"
        t = match
    else:
        t = {"id": len(s["trials"]), "config": config, "metrics": metrics,
             "status": "observed", "t": time.time()}
        s["trials"].append(t)
    save(a.state, s)
    out("submit", {"trial_id": t["id"], "status": "observed"})


def cmd_observe(a):
    s = load(a.state)
    config = json.loads(a.config)
    metrics = json.loads(a.metrics)
    validate_config(s, config)
    _metrics_ok(s, metrics)
    match = next((t for t in in_flight(s) if same_config(s, t["config"], config)), None)
    if match is None:
        pend = [t["config"] for t in in_flight(s)]
        raise LenzError("config matches no submitted in-flight point; nothing was recorded. "
                        "submit it first, or use submit --config --metrics. "
                        f"Outstanding in-flight configs: {json.dumps(pend)}")
    match["metrics"], match["status"] = metrics, "observed"
    save(a.state, s)
    out("observe", {"trial_id": match["id"], "status": "observed",
                    "n_observed": len(observed(s)), "n_in_flight": len(in_flight(s))})


def cmd_trials(a):
    s = load(a.state)
    tr = s["trials"][-a.last:] if a.last else s["trials"]
    out("trials", {"n_total": len(s["trials"]), "trials": [
        {"id": t["id"], "status": t["status"], "config": t["config"], "metrics": t["metrics"]}
        for t in tr]})


def cmd_incumbent(a):
    s = load(a.state)
    b = best_trial(s, only_in_bounds=a.in_bounds)
    if b is None:
        out("incumbent", {"incumbent": None})
    out("incumbent", {"trial_id": b["id"], "config": b["config"], "metrics": b["metrics"],
                      "in_bounds_only": bool(a.in_bounds)})


def cmd_pareto(a):
    s = load(a.state)
    ob = objectives(s)
    if len(ob) < 2:
        raise LenzError("pareto needs two or more objectives")
    pool = [t for t in observed(s) if feasible(s, t) and all(k in t["metrics"] for k in ob)]

    def val(t):
        return [t["metrics"][k] * (1 if d == "min" else -1) for k, d in ob.items()]

    front = []
    for t in pool:
        vt = val(t)
        dominated = any(all(x <= y for x, y in zip(val(u), vt)) and
                        any(x < y for x, y in zip(val(u), vt)) for u in pool if u is not t)
        if not dominated:
            front.append({"trial_id": t["id"], "config": t["config"], "metrics": t["metrics"]})
    out("pareto", {"n_front": len(front), "front": front})


def cmd_set_bounds(a):
    s = load(a.state)
    new = json.loads(a.bounds)
    for k, b in new.items():
        if k not in s["space"]:
            raise LenzError(f"unknown parameter '{k}'")
        sp = s["space"][k]
        if sp["kind"] != "range":
            raise LenzError(f"'{k}' is a choice parameter; bounds apply to ranges only")
        if not (isinstance(b, list) and len(b) == 2 and b[0] < b[1]):
            raise LenzError(f"bounds for '{k}' must be [low, high] with low < high")
        if b[0] < sp["lower"] - 1e-12 or b[1] > sp["upper"] + 1e-12:
            raise LenzError(f"bounds for '{k}' are not a subset of the original domain "
                            f"[{sp['lower']}, {sp['upper']}]")
        s.setdefault("bounds", {})[k] = b
    save(a.state, s)
    out("set-bounds", {"active_bounds": s["bounds"]})


ACQFS = ("noisy_logei", "logei", "pi", "ucb", "sobol", "nehvi", "ehvi")


def cmd_set_acqf(a):
    s = load(a.state)
    if a.acqf not in ACQFS:
        raise LenzError(f"unknown acqf '{a.acqf}'; choose from {list(ACQFS)}")
    s["acqf"] = a.acqf
    if a.beta is not None:
        s["beta"] = a.beta
    save(a.state, s)
    out("set-acqf", {"acqf": s["acqf"], "beta": s.get("beta")})


def cmd_set_objectives(a):
    s = load(a.state)
    new = json.loads(a.objectives)
    if not new or not all(v in MIN_WORDS + MAX_WORDS for v in new.values()):
        raise LenzError("--objectives must map metric names to 'minimize' or 'maximize'")
    bad = [t["id"] for t in observed(s) if any(k not in t["metrics"] for k in new)]
    if bad:
        raise LenzError(f"observed trials {bad} lack some of those metrics")
    s["objectives"] = new
    save(a.state, s)
    out("set-objectives", {"objectives": new})


def cmd_set_constraints(a):
    s = load(a.state)
    cons = json.loads(a.constraints)
    for c in cons:
        if "metric" not in c or ("upper" not in c and "lower" not in c):
            raise LenzError("each constraint needs 'metric' and 'upper' and/or 'lower'")
    s["constraints"] = cons
    save(a.state, s)
    out("set-constraints", {"constraints": cons})


# ---------------------------------------------------------------- model-based commands
def build(s, extra_pending=True):
    warnings.filterwarnings("ignore")
    import torch
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Standardize
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from gpytorch.kernels import MaternKernel, ScaleKernel

    name, d = single_obj(s)
    names = list(s["space"])
    dt = torch.double
    obs = [t for t in observed(s) if name in t["metrics"]]

    def u(config):
        return torch.tensor([to_unit(s["space"][k], config[k]) for k in names], dtype=dt)

    ctx = dict(torch=torch, names=names, name=name, direction=d, u=u, obs=obs, model=None)
    if len(obs) >= 2:
        X = torch.stack([u(t["config"]) for t in obs])
        y = torch.tensor([[t["metrics"][name]] for t in obs], dtype=dt)
        if d == "min":
            y = -y
        model = SingleTaskGP(X, y, outcome_transform=Standardize(m=1))   # BoTorch default kernel + priors
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        ctx.update(X=X, y=y, model=model)
    return ctx


def make_acq(s, ctx, name, Xp, beta):
    from botorch.acquisition.logei import qLogNoisyExpectedImprovement
    from botorch.acquisition.analytic import (LogExpectedImprovement, UpperConfidenceBound,
                                              ProbabilityOfImprovement)
    model, X, y = ctx["model"], ctx["X"], ctx["y"]
    if name == "noisy_logei":
        return qLogNoisyExpectedImprovement(model, X_baseline=X, X_pending=Xp)
    if name == "logei":
        return LogExpectedImprovement(model, best_f=y.max())
    if name == "pi":
        return ProbabilityOfImprovement(model, best_f=y.max())
    if name == "ucb":
        return UpperConfidenceBound(model, beta=float(beta))
    raise LenzError(f"acqf '{name}' is not available for single-objective suggest")


def parse_around(a, s, names):
    """Return (lo, hi, fixed) in unit coords for --around, or None."""
    if a.around is None:
        return None
    best = best_trial(s)
    if best is None:
        raise LenzError("--around needs at least one observed (feasible) trial")
    inc = [to_unit(s["space"][k], best["config"][k]) for k in names]
    lo = [0.0] * len(names)
    hi = [1.0] * len(names)
    fixed = {}
    if a.around == "":
        spec = {k: a.radius for k in names}
        omitted_pinned = False
    else:
        spec = json.loads(a.around)
        omitted_pinned = True
    for i, k in enumerate(names):
        sp = s["space"][k]
        if k not in spec:
            if omitted_pinned:
                fixed[i] = inc[i]
            continue
        v = spec[k]
        if isinstance(v, dict) and "fix" in v:
            fixed[i] = to_unit(sp, v["fix"])
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            if not (0 < v <= 1):
                raise LenzError("radius must be in (0, 1]")
            if sp["kind"] == "choice":
                fixed[i] = inc[i]
            else:
                lo[i], hi[i] = max(0.0, inc[i] - v), min(1.0, inc[i] + v)
        else:
            raise LenzError(f"unsupported --around spec for '{k}'")
    return lo, hi, fixed


# ---------------------------------------------------------------- v2: constrained / multi-objective model building
NUM_RESTARTS = 20   # reference defaults mirror Ax's Modular-BoTorch path
RAW_SAMPLES = 1024


def sobol_seed():
    return int(os.environ.get("LENZ_SEED", "42"))


def n_init(s):
    return int(s.get("n_init") or len(s["space"]))


def build_multi(s, ls_min=None):
    """One GP per objective and per constraint metric (outputs: objectives first, then constraints).

    Objectives are mapped to a maximization frame (minimized ones are negated). Constraint outputs
    stay in raw metric units; BoTorch constraint callables treat a value < 0 as feasible.
    Returns a dict, with model=None when fewer than 2 usable observations exist.
    """
    warnings.filterwarnings("ignore")
    import torch
    from botorch.models import SingleTaskGP, ModelListGP
    from botorch.models.transforms import Standardize
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from gpytorch.kernels import MaternKernel, ScaleKernel
    from gpytorch.constraints import GreaterThan

    ob = objectives(s)
    onames = list(ob)
    cons = s.get("constraints", [])
    cmetrics = []
    for c in cons:
        if c["metric"] not in cmetrics:
            cmetrics.append(c["metric"])
    names = list(s["space"])
    dt = torch.double
    need = onames + cmetrics
    obs = [t for t in observed(s) if all(k in t["metrics"] for k in need)]

    def u(config):
        return torch.tensor([to_unit(s["space"][k], config[k]) for k in names], dtype=dt)

    ctx = dict(torch=torch, names=names, onames=onames, odirs=[ob[k] for k in onames],
               cmetrics=cmetrics, cons=cons, u=u, obs=obs, model=None)
    if len(obs) < 2:
        return ctx
    X = torch.stack([u(t["config"]) for t in obs])
    cols = []
    for k in onames:
        v = torch.tensor([[t["metrics"][k]] for t in obs], dtype=dt)
        cols.append(-v if ob[k] == "min" else v)
    for k in cmetrics:
        cols.append(torch.tensor([[t["metrics"][k]] for t in obs], dtype=dt))
    models = []
    for col in cols:
        lc = GreaterThan(ls_min) if ls_min else None
        kern = (ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=len(names), lengthscale_constraint=lc))
                if ls_min else None)   # None -> BoTorch default kernel + priors
        m = SingleTaskGP(X, col, covar_module=kern, outcome_transform=Standardize(m=1))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(m.likelihood, m))
        models.append(m)
    model = models[0] if len(models) == 1 else ModelListGP(*models)
    ctx.update(X=X, Y=torch.cat(cols[:len(onames)], dim=-1), model=model,
               feas=[feasible(s, t) for t in obs])
    return ctx


def constraint_callables(ctx):
    """BoTorch callables (feasible when < 0) on the model's output index space."""
    k = len(ctx["onames"])
    out_ = []
    for c in ctx["cons"]:
        idx = k + ctx["cmetrics"].index(c["metric"])
        if "upper" in c:
            out_.append(lambda Z, i=idx, b=float(c["upper"]): Z[..., i] - b)
        if "lower" in c:
            out_.append(lambda Z, i=idx, b=float(c["lower"]): b - Z[..., i])
    return out_


def build_acq_v2(s, ctx, name, Xp):
    """Acquisition for constrained and/or multi-objective studies. Returns (acqf, label).

    Two-phase constrained scheme: until a feasible observation exists, maximize the probability of
    feasibility (qLogProbabilityOfFeasibility); afterwards use the constrained improvement acqf.
    Multi-objective: qLogNEHVI ('nehvi') or qLogEHVI ('ehvi') with a reference point inferred from
    the feasible observed front.  Our own reconstruction of the reference behavior (see header).
    """
    torch = ctx["torch"]
    from botorch.acquisition.logei import (qLogProbabilityOfFeasibility, qLogNoisyExpectedImprovement,
                                           qLogExpectedImprovement)
    from botorch.acquisition.objective import GenericMCObjective
    model, X, Y = ctx["model"], ctx["X"], ctx["Y"]
    k = len(ctx["onames"])
    cons = constraint_callables(ctx)
    feas = ctx["feas"]
    any_feas = any(feas)
    if cons and not any_feas:
        return qLogProbabilityOfFeasibility(model, constraints=cons, X_pending=Xp), "feasibility"
    fmask = torch.tensor(feas, dtype=torch.bool) if cons else torch.ones(X.shape[0], dtype=torch.bool)
    if k == 1:
        obj = GenericMCObjective(lambda Z, X=None: Z[..., 0])
        if name == "logei":
            return qLogExpectedImprovement(model, best_f=Y[fmask, 0].max(), objective=obj,
                                           constraints=cons or None, X_pending=Xp), "constrained_logei"
        if name == "noisy_logei":
            return qLogNoisyExpectedImprovement(model, X_baseline=X, objective=obj,
                                                constraints=cons or None, X_pending=Xp), "constrained_lognei"
        raise LenzError(f"acqf '{name}' is not available for constrained suggest; use noisy_logei or logei")
    from botorch.acquisition.multi_objective.logei import (qLogNoisyExpectedHypervolumeImprovement,
                                                           qLogExpectedHypervolumeImprovement)
    from botorch.acquisition.multi_objective.objective import IdentityMCMultiOutputObjective
    from botorch.utils.multi_objective.hypervolume import infer_reference_point
    from botorch.utils.multi_objective.box_decompositions.non_dominated import NondominatedPartitioning
    from botorch.utils.multi_objective.pareto import is_non_dominated
    Yf = Y[fmask]
    front = Yf[is_non_dominated(Yf)]
    ref = infer_reference_point(front)
    obj = IdentityMCMultiOutputObjective(outcomes=list(range(k)))
    if name == "ehvi":
        part = NondominatedPartitioning(ref_point=ref, Y=front)
        return qLogExpectedHypervolumeImprovement(model, ref_point=ref, partitioning=part, objective=obj,
                                                  constraints=cons or None, X_pending=Xp), "logehvi"
    return qLogNoisyExpectedHypervolumeImprovement(model, ref_point=ref, X_baseline=X, objective=obj,
                                                   constraints=cons or None, X_pending=Xp), "lognehvi"


def _note_fallback(state_path, kind, err):
    """Append one line to <state>.fallbacks so every fallback is countable afterwards."""
    try:
        with open(state_path + ".fallbacks", "a") as fh:
            fh.write("%s: %s\n" % (kind, str(err).replace("\n", " ")[:200]))
    except Exception:
        pass


def cmd_suggest(a):
    warnings.filterwarnings("ignore")
    s = load(a.state)
    import torch
    from torch.quasirandom import SobolEngine
    from botorch.optim import optimize_acqf
    names = list(s["space"])
    d = len(names)
    dt = torch.double
    seed = int(os.environ.get("LENZ_SEED", "0")) + len(s["trials"]) if a.seed is None else a.seed
    torch.manual_seed(seed)

    lo, hi = active_bounds_unit(s)
    if a.bounds:
        for k, b in json.loads(a.bounds).items():
            if k not in s["space"]:
                raise LenzError(f"unknown parameter '{k}'")
            sp = s["space"][k]
            if sp["kind"] != "range":
                raise LenzError(f"'{k}' is a choice parameter")
            if b[0] < sp["lower"] - 1e-12 or b[1] > sp["upper"] + 1e-12:
                raise LenzError(f"bounds for '{k}' exceed the original domain")
            i = names.index(k)
            lo[i] = max(lo[i], to_unit(sp, b[0]))
            hi[i] = min(hi[i], to_unit(sp, b[1]))
    fixed = {}
    if a.around is not None and len(objectives(s)) > 1:
        raise LenzError("--around needs a single-objective problem")
    ar = parse_around(a, s, names)
    if ar is not None:
        alo, ahi, fixed = ar
        lo = [max(x, y) for x, y in zip(lo, alo)]
        hi = [min(x, y) for x, y in zip(hi, ahi)]
    for i, v in fixed.items():
        lo[i] = hi[i] = v
    if any(h < l - 1e-12 for l, h in zip(lo, hi)):
        raise LenzError("the search region is empty")
    ulo = torch.tensor(lo, dtype=dt)
    uhi = torch.tensor(hi, dtype=dt)

    moo = len(objectives(s)) > 1
    name = a.acqf or s["acqf"]
    if moo and name not in ("nehvi", "ehvi", "sobol"):
        name = "nehvi"          # default acquisition for multi-objective studies
    if (not moo) and name in ("nehvi", "ehvi"):
        raise LenzError(f"acqf '{name}' needs a multi-objective study")
    n_trials = len(s["trials"])
    warm = n_trials < n_init(s)
    ctx = build_multi(s) if (moo or s.get("constraints")) else build(s)
    method, label, vals = "sobol", "sobol", None
    if warm or ctx["model"] is None or name == "sobol":
        eng = SobolEngine(d, scramble=True, seed=sobol_seed())
        eng.fast_forward(n_trials)
        cand = ulo + eng.draw(a.q).to(dt) * (uhi - ulo)
        reason = "warmup" if warm else "no_model"
    else:
        method, reason = "gp", "model"
        pend = in_flight(s)
        Xp = torch.stack([ctx["u"](t["config"]) for t in pend]) if pend else None
        if moo or s.get("constraints"):
            acq, label = build_acq_v2(s, ctx, name, Xp)
        else:
            acq = make_acq(s, ctx, name, Xp, a.beta if a.beta is not None else s.get("beta", 2.0))
            label = name
            if a.q > 1 and name != "noisy_logei":
                raise LenzError(f"acqf '{name}' supports --q 1 only")
        def _opt(acq_):
            return optimize_acqf(acq_, bounds=torch.stack([ulo, uhi]), q=a.q, num_restarts=NUM_RESTARTS,
                                 raw_samples=RAW_SAMPLES, sequential=a.q > 1,
                                 fixed_features=fixed or None)
        try:
            cand, v = _opt(acq)
            vals = float(v.reshape(-1)[-1])
        except Exception as e1:
            _note_fallback(a.state, "first_attempt_failed", e1)
            try:
                if not (moo or s.get("constraints")):
                    raise e1
                ctx2 = build_multi(s, ls_min=0.05)        # retry with lengthscales bounded below
                acq2, label = build_acq_v2(s, ctx2, name, Xp)
                cand, v = _opt(acq2)
                vals = float(v.reshape(-1)[-1])
                reason = "model_ls_min_fallback"
                _note_fallback(a.state, "ls_min_retry_ok", "")
            except Exception as e2:
                _note_fallback(a.state, "sobol_fallback", e2)
                eng = SobolEngine(d, scramble=True, seed=sobol_seed())
                eng.fast_forward(n_trials)
                cand = ulo + eng.draw(a.q).to(dt) * (uhi - ulo)
                method, label, reason, vals = "sobol", "sobol", "fallback_sobol", None
    cands = []
    for j in range(cand.shape[0]):
        cfg = {k: from_unit(s["space"][k], float(cand[j, i])) for i, k in enumerate(names)}
        cands.append({"config": cfg})
    res = {"method": method, "acqf": label, "reason": reason, "q": a.q, "candidates": cands}
    if vals is not None:
        res["acquisition_value"] = round(vals, 6)
    out("suggest", res)


def cmd_diagnostics(a):
    s = load(a.state)
    ctx = build(s)
    if ctx["model"] is None:
        raise LenzError("need at least 2 observed trials to fit the surrogate")
    torch, model = ctx["torch"], ctx["model"]
    model.eval()
    with torch.no_grad():
        Xtr, ytr = model.train_inputs[0], model.train_targets
        K = model.covar_module(Xtr).evaluate()
        noise = model.likelihood.noise.reshape(-1)[0]
        Kinv = torch.linalg.inv(K + noise * torch.eye(K.shape[0], dtype=K.dtype))
        loo = ytr - (Kinv @ ytr) / torch.diagonal(Kinv)
        r2 = 1.0 - ((ytr - loo) ** 2).sum() / ((ytr - ytr.mean()) ** 2).sum()
        ls = getattr(model.covar_module, "base_kernel", model.covar_module).lengthscale.reshape(-1)
        sens = (1.0 / ls) / (1.0 / ls).sum()
    names = ctx["names"]
    out("diagnostics", {
        "n_observed": int(Xtr.shape[0]), "cv_r2": round(float(r2), 4),
        "noise": round(float(noise), 6),
        "lengthscales": {n: round(float(v), 4) for n, v in zip(names, ls)},
        "sensitivity": {n: round(float(v), 4) for n, v in zip(names, sens)}})


def cmd_predict(a):
    s = load(a.state)
    ctx = build(s)
    if ctx["model"] is None:
        raise LenzError("need at least 2 observed trials to fit the surrogate")
    torch = ctx["torch"]
    cfgs = json.loads(a.configs)
    for c in cfgs:
        validate_config(s, c)
    Xq = torch.stack([ctx["u"](c) for c in cfgs])
    post = ctx["model"].posterior(Xq)
    mean = post.mean.squeeze(-1).detach()
    std = post.variance.squeeze(-1).detach().sqrt()
    if ctx["direction"] == "min":
        mean = -mean
    preds = [{"config": c, "mean": round(float(m), 6), "std": round(float(sd), 6)}
             for c, m, sd in zip(cfgs, mean, std)]
    if s.get("constraints"):
        c2 = build_multi(s)
        if c2["model"] is not None and c2["cmetrics"]:
            from torch.distributions import Normal
            k = len(c2["onames"])
            mods = c2["model"].models if hasattr(c2["model"], "models") else [c2["model"]]
            post_c = {m_: mods[k + i].posterior(Xq) for i, m_ in enumerate(c2["cmetrics"])}
            N = Normal(torch.tensor(0.0, dtype=Xq.dtype), torch.tensor(1.0, dtype=Xq.dtype))
            for j, p in enumerate(preds):
                pf = 1.0
                for c in c2["cons"]:
                    pc = post_c[c["metric"]]
                    mu = float(pc.mean[j, 0])
                    sd = max(float(pc.variance[j, 0]) ** 0.5, 1e-12)
                    if "upper" in c:
                        pf *= float(N.cdf(torch.tensor((c["upper"] - mu) / sd, dtype=Xq.dtype)))
                    if "lower" in c:
                        pf *= 1.0 - float(N.cdf(torch.tensor((c["lower"] - mu) / sd, dtype=Xq.dtype)))
                p["prob_feasible"] = round(pf, 4)
    out("predict", {"predictions": preds})


def cmd_score(a):
    s = load(a.state)
    ctx = build(s)
    if ctx["model"] is None:
        raise LenzError("need at least 2 observed trials to fit the surrogate")
    torch = ctx["torch"]
    name = a.acqf or s["acqf"]
    cfgs = json.loads(a.configs)
    for c in cfgs:
        validate_config(s, c)
    acq = make_acq(s, ctx, name, None, a.beta if a.beta is not None else s.get("beta", 2.0))
    Xq = torch.stack([ctx["u"](c) for c in cfgs]).unsqueeze(1)
    with torch.no_grad():
        v = acq(Xq).reshape(-1)
    out("score", {"acqf": name, "scores": [
        {"config": c, "score": round(float(x), 6)} for c, x in zip(cfgs, v)]})


# ---------------------------------------------------------------- CLI
def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--state", default=DEFAULT_STATE)
    p = argparse.ArgumentParser(prog="lenz")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, *args):
        sp = sub.add_parser(name, parents=[common])
        for flags, kw in args:
            sp.add_argument(*flags, **kw)
        sp.set_defaults(fn=fn)

    add("create", cmd_create, (["--space"], dict(required=True)),
        (["--objectives"], dict(required=True)), (["--constraints"], dict(default="[]")),
        (["--acqf"], dict(default="noisy_logei")), (["--force"], dict(action="store_true")))
    add("status", cmd_status)
    add("suggest", cmd_suggest, (["--q"], dict(type=int, default=1)),
        (["--around"], dict(nargs="?", const="", default=None)),
        (["--radius"], dict(type=float, default=0.1)), (["--bounds"], dict(default=None)),
        (["--acqf"], dict(default=None)), (["--beta"], dict(type=float, default=None)),
        (["--seed"], dict(type=int, default=None)))
    add("submit", cmd_submit, (["--config"], dict(required=True)),
        (["--metrics"], dict(default=None)))
    add("observe", cmd_observe, (["--config"], dict(required=True)),
        (["--metrics"], dict(required=True)))
    add("trials", cmd_trials, (["--last"], dict(type=int, default=0)))
    add("incumbent", cmd_incumbent, (["--in-bounds"], dict(action="store_true")))
    add("pareto", cmd_pareto)
    add("set-bounds", cmd_set_bounds, (["--bounds"], dict(required=True)))
    add("set-acqf", cmd_set_acqf, (["--acqf"], dict(required=True)),
        (["--beta"], dict(type=float, default=None)))
    add("set-objectives", cmd_set_objectives, (["--objectives"], dict(required=True)))
    add("set-constraints", cmd_set_constraints, (["--constraints"], dict(required=True)))
    add("diagnostics", cmd_diagnostics)
    add("predict", cmd_predict, (["--configs"], dict(required=True)))
    add("score", cmd_score, (["--configs"], dict(required=True)),
        (["--acqf"], dict(default=None)), (["--beta"], dict(type=float, default=None)))

    try:
        a = p.parse_args()
    except SystemExit as e:
        if e.code not in (0, None):
            print(json.dumps({"ok": False, "command": "lenz", "error": "bad arguments (see usage above)"}))
        raise
    try:
        a.fn(a)
    except SystemExit:
        raise
    except Exception as e:
        out(a.cmd, ok=False, error=f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    main()

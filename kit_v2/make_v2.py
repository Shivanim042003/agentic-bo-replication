"""Build lenz_v2.py from lenz_paper.py: python make_v2.py <lenz_paper.py> <out lenz_v2.py>"""
import hashlib, sys
src = open(sys.argv[1]).read()
BASE_MD5 = "352a7ce357de27b46cedf95d67e388be"
got = hashlib.md5(open(sys.argv[1], "rb").read()).hexdigest()
if got != BASE_MD5:
    sys.exit("input md5 %s differs from expected %s: not the lenz_paper.py this patch was made for" % (got, BASE_MD5))
NEW_SUGGEST = '''# ---------------------------------------------------------------- v2: constrained / multi-objective model building
NUM_RESTARTS = 20   # reference defaults mirror Ax's Modular-BoTorch path
RAW_SAMPLES = 1024


def sobol_seed():
    return int(os.environ.get("LENZ_SEED", "42"))


def n_init(s):
    return int(s.get("n_init") or len(s["space"]))


def build_multi(s):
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
        kern = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=len(names)))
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
        cand, v = optimize_acqf(acq, bounds=torch.stack([ulo, uhi]), q=a.q, num_restarts=NUM_RESTARTS,
                                raw_samples=RAW_SAMPLES, sequential=a.q > 1,
                                fixed_features=fixed or None)
        vals = float(v.reshape(-1)[-1])
    cands = []
    for j in range(cand.shape[0]):
        cfg = {k: from_unit(s["space"][k], float(cand[j, i])) for i, k in enumerate(names)}
        cands.append({"config": cfg})
    res = {"method": method, "acqf": label, "reason": reason, "q": a.q, "candidates": cands}
    if vals is not None:
        res["acquisition_value"] = round(vals, 6)
    out("suggest", res)


'''
OLD_PRED = '''    out("predict", {"predictions": [
        {"config": c, "mean": round(float(m), 6), "std": round(float(sd), 6)}
        for c, m, sd in zip(cfgs, mean, std)]})'''
NEW_PRED = '''    preds = [{"config": c, "mean": round(float(m), 6), "std": round(float(sd), 6)}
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
    out("predict", {"predictions": preds})'''
OLD_DOC = '''Multi-objective suggest and constrained suggest are NOT implemented in this build
(they raise a clear error); pareto and set-constraints bookkeeping work.
'''
NEW_DOC = '''v2: constrained suggest (feasibility phase, then constrained log-EI) and multi-objective
suggest (qLogNEHVI / qLogEHVI) are implemented; Sobol warm-up of n_init = dimension points
(seed LENZ_SEED or 42); optimizer 20 restarts / 1024 raw samples.

Written independently for this replication. The design (GP, acquisition choices, defaults) follows the
publicly released reference implementation, facebookresearch/sara (Meta Platforms, Inc.; CC BY-NC 4.0),
which we read only as a reference; no code was copied. Reference-point inference and some details
are our own choices.
'''
i = src.index("def cmd_suggest(a):")
j = src.index("def cmd_diagnostics(a):")
src = src[:i] + NEW_SUGGEST + src[j:]
assert OLD_PRED in src and OLD_DOC in src
src = src.replace(OLD_PRED, NEW_PRED).replace(OLD_DOC, NEW_DOC)
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2], len(src.splitlines()), "lines")

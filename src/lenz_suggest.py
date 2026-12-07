import json
import warnings


def register(sub, load, out, objective_info):
    c = sub.add_parser("suggest")
    c.add_argument("--q", type=int, default=1)
    c.add_argument("--around", action="store_true")
    c.add_argument("--radius", type=float, default=0.1)
    c.add_argument("--bounds", default=None)
    c.add_argument("--seed", type=int, default=None)

    def cmd_suggest(a):
        warnings.filterwarnings("ignore")
        import torch
        from torch.quasirandom import SobolEngine
        from botorch.models import SingleTaskGP
        from botorch.models.transforms import Standardize
        from botorch.fit import fit_gpytorch_mll
        from botorch.optim import optimize_acqf
        from botorch.acquisition.logei import qLogNoisyExpectedImprovement
        from botorch.acquisition.analytic import LogExpectedImprovement, UpperConfidenceBound
        from gpytorch.mlls import ExactMarginalLogLikelihood
        from gpytorch.kernels import MaternKernel, ScaleKernel

        s = load()
        names = list(s["space"])
        d = len(names)
        dt = torch.double
        lo = torch.tensor([float(s["space"][k][0]) for k in names], dtype=dt)
        hi = torch.tensor([float(s["space"][k][1]) for k in names], dtype=dt)
        span = hi - lo
        obj, direction = objective_info(s)
        obs = [t for t in s["trials"] if t["status"] == "observed"]
        pend = [t for t in s["trials"] if t["status"] == "pending"]
        if a.seed is not None:
            torch.manual_seed(a.seed)

        def to_unit(config):
            return (torch.tensor([float(config[k]) for k in names], dtype=dt) - lo) / span

        ulo = torch.zeros(d, dtype=dt)
        uhi = torch.ones(d, dtype=dt)
        if a.bounds:
            b = json.loads(a.bounds)
            for i, k in enumerate(names):
                if k in b:
                    ulo[i] = max(0.0, (b[k][0] - lo[i].item()) / span[i].item())
                    uhi[i] = min(1.0, (b[k][1] - lo[i].item()) / span[i].item())
        if a.around:
            if not obs:
                raise ValueError("--around needs at least one observed trial")
            pick = min if direction == "min" else max
            best = pick(obs, key=lambda t: t["metrics"][obj])
            inc = to_unit(best["config"])
            ulo = torch.maximum(ulo, inc - a.radius)
            uhi = torch.minimum(uhi, inc + a.radius)
        if bool((uhi <= ulo).any()):
            raise ValueError("the search region is empty")

        method = "sobol"
        if len(obs) < 2:
            u = SobolEngine(d, scramble=True, seed=a.seed).draw(a.q).to(dt)
            cand = ulo + u * (uhi - ulo)
        else:
            method = "gp"
            X = torch.stack([to_unit(t["config"]) for t in obs])
            y = torch.tensor([[t["metrics"][obj]] for t in obs], dtype=dt)
            if direction == "min":
                y = -y
            Xp = torch.stack([to_unit(t["config"]) for t in pend]) if pend else None
            kernel = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=d))
            model = SingleTaskGP(X, y, covar_module=kernel, outcome_transform=Standardize(m=1))
            fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
            name = s["acqf"]
            if name == "noisy_logei":
                acq = qLogNoisyExpectedImprovement(model, X_baseline=X, X_pending=Xp)
            elif name == "logei":
                if a.q != 1:
                    raise ValueError("logei supports --q 1 only")
                acq = LogExpectedImprovement(model, best_f=y.max())
            elif name == "ucb":
                if a.q != 1:
                    raise ValueError("ucb supports --q 1 only")
                acq = UpperConfidenceBound(model, beta=float(s.get("beta", 2.0)))
            else:
                raise ValueError(f"unknown acquisition function '{name}'")
            cand, _ = optimize_acqf(acq, bounds=torch.stack([ulo, uhi]), q=a.q,
                                    num_restarts=10, raw_samples=512, sequential=a.q > 1)
        pts = lo + cand.to(dt) * span
        configs = [{k: round(float(pts[j, i]), 6) for i, k in enumerate(names)}
                   for j in range(pts.shape[0])]
        out("suggest", {"method": method, "acqf": s["acqf"], "q": a.q, "candidates": configs})

    c.set_defaults(fn=cmd_suggest)

import json
import warnings


def register(sub, load, out, objective_info):
    p = sub.add_parser("predict")
    p.add_argument("--configs", required=True)
    d = sub.add_parser("diagnostics")
    sc = sub.add_parser("score")
    sc.add_argument("--configs", required=True)
    sc.add_argument("--acqf", default=None)
    sc.add_argument("--beta", type=float, default=2.0)

    def setup():
        warnings.filterwarnings("ignore")
        import torch
        from botorch.models import SingleTaskGP
        from botorch.models.transforms import Standardize
        from botorch.fit import fit_gpytorch_mll
        from gpytorch.mlls import ExactMarginalLogLikelihood
        from gpytorch.kernels import MaternKernel, ScaleKernel

        s = load()
        names = list(s["space"])
        dt = torch.double
        lo = torch.tensor([float(s["space"][k][0]) for k in names], dtype=dt)
        hi = torch.tensor([float(s["space"][k][1]) for k in names], dtype=dt)
        span = hi - lo
        obj, direction = objective_info(s)
        obs = [t for t in s["trials"] if t["status"] == "observed"]
        if len(obs) < 2:
            raise ValueError("need at least 2 observed trials to fit the surrogate")

        def to_unit(config):
            return (torch.tensor([float(config[k]) for k in names], dtype=dt) - lo) / span

        X = torch.stack([to_unit(t["config"]) for t in obs])
        y = torch.tensor([[t["metrics"][obj]] for t in obs], dtype=dt)
        if direction == "min":
            y = -y
        kernel = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=len(names)))
        model = SingleTaskGP(X, y, outcome_transform=Standardize(m=1))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        return dict(torch=torch, s=s, names=names, direction=direction, to_unit=to_unit,
                    X=X, y=y, model=model)

    def cmd_predict(a):
        c = setup()
        torch = c["torch"]
        cfgs = json.loads(a.configs)
        Xq = torch.stack([c["to_unit"](g) for g in cfgs])
        post = c["model"].posterior(Xq)
        mean = post.mean.squeeze(-1).detach()
        std = post.variance.squeeze(-1).detach().sqrt()
        if c["direction"] == "min":
            mean = -mean
        out("predict", {"predictions": [
            {"config": g, "mean": round(float(m), 6), "std": round(float(sd), 6)}
            for g, m, sd in zip(cfgs, mean, std)]})

    def cmd_score(a):
        c = setup()
        torch = c["torch"]
        from botorch.acquisition.logei import qLogNoisyExpectedImprovement
        from botorch.acquisition.analytic import LogExpectedImprovement, UpperConfidenceBound
        name = a.acqf or c["s"]["acqf"]
        cfgs = json.loads(a.configs)
        Xq = torch.stack([c["to_unit"](g) for g in cfgs]).unsqueeze(1)
        model = c["model"]
        if name == "noisy_logei":
            acq = qLogNoisyExpectedImprovement(model, X_baseline=c["X"])
        elif name == "logei":
            acq = LogExpectedImprovement(model, best_f=c["y"].max())
        elif name == "ucb":
            acq = UpperConfidenceBound(model, beta=a.beta)
        else:
            raise ValueError(f"unknown acquisition function '{name}'")
        with torch.no_grad():
            vals = acq(Xq).reshape(-1)
        out("score", {"acqf": name, "scores": [
            {"config": g, "score": round(float(v), 6)} for g, v in zip(cfgs, vals)]})

    def cmd_diagnostics(a):
        c = setup()
        torch = c["torch"]
        model = c["model"]
        model.eval()
        with torch.no_grad():
            Xtr = model.train_inputs[0]
            ytr = model.train_targets
            K = model.covar_module(Xtr).evaluate()
            noise = model.likelihood.noise.reshape(-1)[0]
            Kinv = torch.linalg.inv(K + noise * torch.eye(K.shape[0], dtype=K.dtype))
            diag = torch.diagonal(Kinv)
            loo_mean = ytr - (Kinv @ ytr) / diag
            r2 = 1.0 - ((ytr - loo_mean) ** 2).sum() / ((ytr - ytr.mean()) ** 2).sum()
            ls = getattr(model.covar_module, "base_kernel", model.covar_module).lengthscale.reshape(-1)
            sens = (1.0 / ls) / (1.0 / ls).sum()
            out("diagnostics", {
                "n_observed": int(Xtr.shape[0]),
                "loo_r2": round(float(r2), 4),
                "noise": round(float(noise), 6),
                "outputscale": round(float(model.covar_module.outputscale), 4) if hasattr(model.covar_module, "outputscale") else None,
                "lengthscales": {n: round(float(v), 4) for n, v in zip(c["names"], ls)},
                "sensitivities": {n: round(float(v), 4) for n, v in zip(c["names"], sens)},
            })

    p.set_defaults(fn=cmd_predict)
    sc.set_defaults(fn=cmd_score)
    d.set_defaults(fn=cmd_diagnostics)

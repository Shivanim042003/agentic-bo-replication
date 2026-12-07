import numpy as np
import torch
from scipy.stats import qmc
from botorch.models import SingleTaskGP
from botorch.models.transforms import Standardize
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.kernels import MaternKernel, ScaleKernel
from benchmarks import hartmann6, regret


def bo_logei(seed, budget=50, dim=6, n_init=5):
    """GP + logEI Bayesian optimization. Returns best regret after each trial."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    sobol = qmc.Sobol(d=dim, scramble=True, seed=seed)
    X = torch.tensor(sobol.random(n_init), dtype=torch.double)
    Y = torch.tensor([[-hartmann6(x.numpy())] for x in X], dtype=torch.double)
    bounds = torch.stack([torch.zeros(dim), torch.ones(dim)]).double()
    curve = [regret(-Y[: i + 1].max().item()) for i in range(n_init)]
    while len(X) < budget:
        kernel = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=dim))
        gp = SingleTaskGP(X, Y, covar_module=kernel, outcome_transform=Standardize(m=1))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
        acq = LogExpectedImprovement(gp, best_f=Y.max())
        x_new, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=10, raw_samples=512)
        y_new = torch.tensor([[-hartmann6(x_new[0].numpy())]], dtype=torch.double)
        X = torch.cat([X, x_new])
        Y = torch.cat([Y, y_new])
        curve.append(regret(-Y.max().item()))
    return curve

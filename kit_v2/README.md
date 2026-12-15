# kit_v2: rebuilt lenz backend + new benchmarks (autopilot, no LLM)

Written independently for this replication. The design (GP, acquisition choices, defaults) follows the publicly
released reference implementation, facebookresearch/sara (Meta Platforms, Inc.; CC BY-NC 4.0), which we read only
as a reference. No code was copied. Reference-point inference and some details are our own choices.

## What is here
- lenz_v2.py: our lenz CLI backend with constrained suggest (feasibility phase, then constrained log-EI) and
  multi-objective suggest (qLogNEHVI / qLogEHVI), Sobol warm-up of n_init = dimension points, optimizer 20 restarts /
  1024 raw samples. Built from kit_paper/lenz_paper.py by make_v2.py.
- lenz_v2b.py: lenz_v2.py plus a fallback used only when the acquisition optimizer fails in a multi-objective or
  constrained step (retry once with lengthscales bounded below by 0.05, then a Sobol point; every fallback is logged
  to <state>.fallbacks). Steps that succeed give identical output. Built by make_v2b.py.
- bench_new.py: benchmarks. run_autopilot_new.py / run_autopilot_v2b.py: drivers (no LLM). baselines_new.py: random
  and scrambled-Sobol baselines on the same functions and seeds.
- results_cons/, results_bo/: result JSONs (best-so-far curves per seed) and baselines_*.json summaries.

## Results (10 seeds each, median)
| problem | metric | lenz v2 | Sobol | random |
|---|---|---|---|---|
| Constrained Hartmann-6, 100 evals | regret (lower better) | 0.005 | 1.27 | 1.10 |
| Bi-objective 2-D, 40 evals | hypervolume (higher better) | 1.21 | 1.01 | 1.05 |
| Bi-objective 4-D, 60 evals | hypervolume | 5.84 | 2.89 | 3.16 |
| Bi-objective 6-D, 80 evals | hypervolume | 8.49 | 3.42 | 3.07 |
| Bi-objective 8-D, 120 evals | hypervolume | 10.80 | 3.37 | 3.44 |

## Caveats
- The constraint in constrained Hartmann-6 is ASSUMED: c(x) = 0.6 - (x0 + x1) <= 0. The paper's constraint function is
  not published. This is not the paper's benchmark.
- Bi-objective problems: two independent random-Fourier-feature GP sample paths (M=1028, lengthscale 0.2) following
  appendix A.1 of the paper; the hypervolume frame (maximization frame -f, reference point (0,0)) is our reading.
- Four of the ten constrained seeds (3, 4, 5, 7) plateau near regret 0.22; the cause is not verified.
- One fallback step occurred in total (6-D seed 9, retry with bounded lengthscales succeeded). The original lenz_v2
  failure on that step is kept in results_bo/crash_log_d6_seed9_lenz_v2.txt. Cause: with 8 points in 6 dimensions the
  GP fit drove one lengthscale to about 5e-10, giving NaN acquisition gradients at boundary points.
- These are our results with our rebuilt backend against random and Sobol. They are not compared with the paper's
  own numbers for these benchmarks.

## Update: Ax baseline on the bi-objective problems (10 seeds each, median hypervolume at full budget)
Ax 1.3.1 default generation strategy (ax_bo.py, run_ax_queue.sh, compare_ax.py), same GP functions and seeds.
| problem | lenz v2 | Ax | Sobol | random |
|---|---|---|---|---|
| Bi-objective 2-D, 40 evals | 1.21 | 1.36 | 1.01 | 1.05 |
| Bi-objective 4-D, 60 evals | 5.84 | 5.35 | 2.89 | 3.16 |
| Bi-objective 6-D, 80 evals | 8.49 | 8.96 | 3.42 | 3.07 |
| Bi-objective 8-D, 120 evals | 10.80 | 11.22 | 3.37 | 3.44 |

Lenz v2 and Ax are within a few percent of each other (lenz ahead at 4-D, Ax ahead in the other three) and both are
well ahead of Sobol and random, with the gap growing with dimension. With 10 seeds and wide seed-to-seed spread the
small differences between lenz v2 and Ax are not meaningful.

## Update: Ax on constrained Hartmann-6 (ASSUMED constraint, 10 seeds, median regret, lower is better)
Ax 1.3.1 default strategy with the outcome constraint c <= 0 (ax_cons.py, compare_ax_cons.py).
| | @20 | @50 | @100 |
|---|---|---|---|
| lenz v2 | 1.006 | 0.009 | 0.005 |
| Ax | 0.323 | 0.228 | 0.223 |
| Sobol | 2.046 | 1.790 | 1.269 |
| random | 2.280 | 1.729 | 1.099 |

Ax is faster early. Lenz v2 reaches regret near 0 in 6 of 10 seeds; Ax in 1 (seed 2, 0.005; seed 9 reaches 0.066).
Eight Ax seeds and four lenz seeds stop at regret 0.22. Because two different optimizers stall at the same value,
this is likely a second local optimum of our assumed constrained function (not checked directly). 10 seeds, no
statistical test.

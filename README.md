
# Replicating Agentic Bayesian Optimization with a Local Model



Replication attempt of "Agentic Bayesian Optimization through Surrogate-Augmented Autoresearch"

(Brunzema et al., arXiv:2608.00316) on the University of Minnesota Supercomputing Institute (MSI),

using a local Qwen2.5-14B-Instruct model instead of Claude. No external API calls are made.



## What is here



- src/        agent loops, benchmarks, oracle server, sandbox, baselines, summary scripts

- kit/        original lenz backend and evaluate command (mounted read-only in the sandbox)

- kit_paper/  lenz rebuilt to the paper's command-line specification (lenz_paper.py)

- prompts/    our prompts (SYSTEM*.md, LENZ_REF*.md) and the paper's Appendix F/G prompts (*_PAPER.md)

- results/    one JSON per run (regret curve, evaluations, turns); raw transcripts are not included

- NOTES.txt   running notes kept during the work



## System in one paragraph



A Qwen2.5-14B agent issues one bash command per turn inside an Apptainer sandbox with no network.

It calls lenz (BoTorch SingleTaskGP, Matern-5/2 ARD, Standardize, qLogNoisyExpectedImprovement,

optimize_acqf with 10 restarts and 512 raw samples) to propose points and an evaluate command that

talks to an oracle server outside the sandbox. The oracle counts evaluations, enforces the budget and

records the regret curve. An integrity guard rejects any recorded value that does not match a real

evaluation.



## Main results (median final simple regret, 10 seeds, lower is better)



| Benchmark  | Random | Ax      | lenz autopilot (no LLM) | Agent   |

|------------|--------|---------|-------------------------|---------|

| Branin     | 0.9738 | 0.00074 | 0.00124                 | 0.00147 |

| Hartmann-6 | 1.156  | 0.00588 | 0.00061                 | 0.00058 |

| Ackley-10  | 19.25  | 4.49    | 2.59                    | 1.72    |

| Ackley-20  | 20.51  | 7.22    | not run                 | 5.53    |



The no-LLM autopilot is close to the agent wherever both ran, so most of the performance comes from

the lenz backend, not from the language model. We make no claim of beating the paper.



## Test with the paper's own prompts (Hartmann-6, 3 seeds)



The paper's prompts did not help the 14B model: seeds 0 and 2 stalled near regret 0.12 (the local

minimum), and seed 1 failed because the model never called evaluate. Details are in NOTES.txt.



## Not done



Constrained Hartmann, bi-objective, LCBench, reaction yield, and the LLAMBO and Centaur baselines.



## Notes



- Scripts contain absolute MSI paths (BASE = /users/1/<user>/abo_replication); edit them to run elsewhere.

- Model weights, the Python environment and the container image are not included.

- prompts/SYSTEM_PAPER.md and prompts/LENZ_REF_PAPER.md reproduce text from the paper's appendices;

  keep this repository private or remove them before sharing publicly.


## How to read this repo (added 17 Dec 2026)

This is an independent, local replication of the agentic Bayesian optimization setup in
Brunzema et al., arXiv:2608.00316 ("Sara" agent, "lenz" backend), using a local Qwen2.5-14B-Instruct
agent so that no data leaves MSI. Nothing here is copied from the authors' code
(facebookresearch/sara, CC BY-NC 4.0); we read it only as a reference.

### What is in the repo

| Part | What it is |
|---|---|
| `src/`, `kit/` | The original agent harness, oracle, sandbox and our lenz backend (hand-built kernel, no GP priors) |
| `kit_paper/` | The paper-prompt test (3 seeds on Hartmann-6) |
| `kit_v2/` | Constrained and multi-objective lenz (`lenz_v2`, `lenz_v2b`, `lenz_v3`), autopilot drivers, Ax baselines, reaction-yield runner (`rx.py`) |
| `prior_extension/src_prior/`, `prior_extension/kit_prior/` | Copies with BoTorch's default GP kernel and priors, for the prior test and the reaction-yield agent runs |
| `prior_extension/src_cb/`, `prior_extension/kit_cb/` | Agent setup for constrained Hartmann and bi-objective GP samples (multi-metric oracle, `lenz_v3` kit, prompts `SYSTEM_CB.md` and `LENZ_REF_CB.md`) |
| `results/`, `prior_extension/results_prior/`, `kit_v2/runs_*` | Per-run JSON files; `curve` is best-so-far regret (hypervolume for bi-objective) |

### Findings so far

1. **Core four (Branin, Hartmann-6, Ackley-10, Ackley-20; 10 seeds).** Our agent is competitive with Ax. The backend alone (autopilot, no LLM) is close to the agent, so most of the result comes from the backend.
2. **GP prior test (backend only, 10 seeds).** Switching our hand-built kernel (no priors) to BoTorch's default kernel and priors, as the reference code does, makes Ackley-10 clearly worse (median regret 2.59 to 4.61, Mann-Whitney p = 0.002), which brings it to the paper's level (4.00 / 3.54). Hartmann-6 is suggestive (p = 0.19), Branin and Ackley-20 show no median change. The paper does not state its GP priors, so this follows the reference code.
3. **Reaction yield (budget 40).** Rebuilt from the paper's formula; the widths are *our assumption* (fitted so that Sobol matches the paper). Ax is within about 0.4 of the paper's Ax on three reactions, so the function is about as hard. Agent with the task description, 3 seeds, median regret: Suzuki 1.63, Heck 1.36, Buchwald 17.99, Grignard 3.44. That is in lenz's own range on three reactions, worse on Buchwald, and short of the paper's Sara (0.34 to 1.83 for Opus).
4. **Constrained Hartmann and bi-objective, backend only (10 seeds).** Level with Ax on bi-objective; on constrained Hartmann, lenz reaches the optimum more often, Ax is faster early. The constraint is our stand-in: the paper does not define its constraint.
5. **Agent on constrained Hartmann and bi-objective GP samples (Qwen2.5-14B, default-prior backend, 3 seeds).** Bi-objective hypervolume, median: 2-D 1.06, 4-D 6.32, 6-D 9.30, 8-D 10.96, against lenz v3 1.08 / 7.92 / 7.97 / 12.11 and Ax 1.10 / 5.24 / 10.52 / 12.54. The agent is in the same range, a little behind on 2-D and 8-D, ahead of Ax in 6 of 12 same-seed comparisons and of lenz v3 in 4 of 12. On constrained Hartmann the agent stayed at the 0.22 plateau in all 3 seeds (median regret 0.227), where lenz v3 solved 2 of the same 3 and lenz v2 all 3. Cause not yet investigated.
6. **Agent on Ackley-10 with the default-prior backend (3 seeds).** Final regret, agent: 5.62 / 3.63 / 6.65 (median 5.62). The backend alone on the same seeds: 20.8 / 6.54 / 4.34 (median 6.54). The agent avoided the backend's bad seed 0 and was steadier, but three seeds are too few to rank them, and both are above the paper's Sara (about 3.5 to 4.0). The backend file `lenz_ackley10_seed*.json` is assumed to be the default-prior backend.

### Caveats (please read)

- Different LLM (Qwen2.5-14B, 3 to 10 seeds) from the paper (Opus / GPT-5.5, 10 seeds). Agent results with 3 seeds are anecdotal.
- The agent has been re-run with the default-prior backend on Ackley-10 only (3 seeds). Branin, Hartmann-6 and Ackley-20 have only had the backend re-run.
- Reaction-yield widths and the constrained-Hartmann constraint are our assumptions.
- Not done: LCBench (needs the HPO surrogates), LLAMBO and Centaur baselines, the scaling-law benchmark, most ablations in the paper's section 6.5, and agent reruns with the default-prior backend on Branin, Hartmann-6 and Ackley-20.
- Harness note: the agent harness originally accepted only a metric named `f` when recording an observation, which silently broke multi-metric problems (all `f1`/`f2` observations were rejected). `prior_extension/src_cb/run_agent.py` now checks every metric. The core-four and reaction-yield runs were unaffected.
- Quota and safety: all runs were done inside one user's own folder on MSI, with the agent in a sealed Apptainer sandbox (no network).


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


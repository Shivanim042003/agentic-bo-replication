LENZ REFERENCE
lenz stores your trials in state.json and proposes new points with a
Gaussian-process model. Every command prints one JSON line:
  {"ok": true, "result": {...}}   or   {"ok": false, ...} on error.

SETUP (once, for d parameters x0..x(d-1))
  lenz create --space '{"x0":[0.0,1.0],"x1":[0.0,1.0]}' --objectives '{"f":"min"}'
  lenz status

LOOP
  lenz suggest --q 5 --seed 0          first call: 5 space-filling points
  lenz suggest --q 1 --seed 7          later calls: one point at a time
      -> result.candidates is a list of configs, e.g. [{"x0":0.31,"x1":0.72}]
  evaluate '{"x0":0.31,"x1":0.72}'     runs the real function (costs 1 budget)
      -> result.metrics.f is the value, result.remaining is budget left
  lenz observe --config '{"x0":0.31,"x1":0.72}' --metrics '{"f":1.234}'
      records the result in lenz. Do this after EVERY evaluate.

INSPECT
  lenz trials --last 10      recent evaluations
  lenz incumbent             best point so far

Use a different --seed on every suggest call.
Stop when evaluate reports the budget is exhausted, then reply DONE.

MODEL TOOLS (use these to understand the surrogate before deciding)
  lenz diagnostics
      model fit quality: leave-one-out R2, noise level, outputscale,
      per-parameter lengthscales and sensitivities. Low R2 means the model
      is unreliable; short lengthscale means that parameter matters a lot.
  lenz predict --configs '[{"x0":0.3,"x1":0.6},{"x0":0.8,"x1":0.2}]'
      model mean and std at the given points (original objective units).
  lenz score --configs '[{"x0":0.3,"x1":0.6}]' [--acqf noisy_logei|logei|ucb] [--beta 2.0]
      acquisition value at the given points. Higher is better.

RECONFIGURE (changes how future suggest calls search)
  lenz set-bounds --bounds '{"x0":[0.2,0.8],"x1":[0.0,0.5]}'
      narrows (or widens) the region suggest searches. Existing trials are kept.
      Parameters stay inside [0,1] for evaluate.
  lenz set-acqf noisy_logei | logei | ucb   (syntax: lenz set-acqf --acqf ucb --beta 2.0)
      noisy_logei: robust default. logei: exploit-leaning. ucb: tunable exploration (--beta).

ADVICE
  Run lenz diagnostics every ~10 evaluations. A poor fit means keep exploring
  with noisy_logei. A good fit means you may try ucb with a small beta.
  CAUTION: narrowing bounds is risky with few observations, because the best
  region may lie outside the box you choose. Do not change bounds before 40
  evaluations, and never shrink any parameter below half of its [0,1] range.

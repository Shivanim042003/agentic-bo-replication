LENZ REFERENCE
lenz stores your trials in state.json and proposes new points with a
Gaussian-process model. Every command prints one JSON line:
  {"ok": true, "result": {...}}   or   {"ok": false, ...} on error.

SETUP (once, for d parameters x0..x(d-1))
  lenz create --space '{"x0":{"kind":"range","lower":0.0,"upper":1.0},"x1":{"kind":"range","lower":0.0,"upper":1.0}}' --objectives '{"f":"min"}'
  With a constraint metric c (feasible when c <= 0), add:
      --constraints '[{"metric":"c","upper":0.0}]'
  With two objectives that are both minimized:
      --objectives '{"f1":"min","f2":"min"}'
  lenz status

LOOP
  lenz suggest --q 1 --seed 0         one point per call (the first d calls are space-filling warm-up points)
      -> result.candidates is a list; each entry has the point under "config",
         e.g. {"config": {"x0":0.31,"x1":0.72}}
  evaluate '{"x0":0.31,"x1":0.72}'    runs the real function (costs 1 budget)
      -> result.metrics holds every metric (f, or f and c, or f1 and f2); result.remaining is budget left
  lenz observe --config '{"x0":0.31,"x1":0.72}' --metrics '{"f":1.234}'
      records the result in lenz. Do this after EVERY evaluate, and put EVERY metric that evaluate
      returned into --metrics (for example '{"f":1.234,"c":-0.2}' or '{"f1":-0.4,"f2":-0.7}').

INSPECT
  lenz trials --last 10      recent evaluations
  lenz incumbent             best point so far (single objective problems)
  lenz pareto                non-dominated points so far (two objectives)

Use a different --seed on every suggest call.
Stop when evaluate reports the budget is exhausted, then reply DONE.

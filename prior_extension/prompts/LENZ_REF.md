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

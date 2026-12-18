"""Generalize the observe check in src_cb/run_agent.py from the single metric 'f' to all metrics.
All-or-nothing; touches only src_cb/run_agent.py."""
import os, sys
p = os.path.expanduser("~/abo_replication/src_cb/run_agent.py")
s = open(p).read()
edits = [
 ("        f = json.loads(tok[tok.index('--metrics') + 1])['f']\n",
  "        f = {k: float(v) for k, v in json.loads(tok[tok.index('--metrics') + 1]).items()}\n"),
 ("    if key not in evals_seen or abs(evals_seen[key] - f) > 1e-9 * max(1.0, abs(f)):\n"
  "        return 'REJECTED: this config and value do not match any evaluate result. Run evaluate first, then copy its f exactly.'\n",
  "    seen = evals_seen.get(key)\n"
  "    if seen is None or set(f) != set(seen) or any(abs(seen[k] - f[k]) > 1e-9 * max(1.0, abs(f[k])) for k in seen):\n"
  "        return 'REJECTED: this config and its metrics do not match any evaluate result. Run evaluate first, then copy every metric exactly.'\n"),
 ("            evals_seen[json.dumps(cfg, sort_keys=True)] = r['result']['metrics']['f']\n",
  "            evals_seen[json.dumps(cfg, sort_keys=True)] = {k: float(v) for k, v in r['result']['metrics'].items()}\n"),
]
for old, new in edits:
    if s.count(old) != 1:
        sys.exit("ABORT: expected 1 x %r, found %d (nothing written)" % (old[:60], s.count(old)))
for old, new in edits:
    s = s.replace(old, new)
open(p, "w").write(s)
print("patched run_agent.py (3 edits)")

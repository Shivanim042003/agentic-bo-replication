import argparse
import json
import os
import sys
import time

STATE = os.environ.get("LENZ_STATE", "state.json")


def load():
    with open(STATE) as f:
        return json.load(f)


def save(state):
    with open(STATE, "w") as f:
        json.dump(state, f, indent=2)


def out(command, result=None, ok=True, error=None):
    """Every lenz command prints exactly one JSON line."""
    envelope = {"ok": ok, "command": command, "result": result}
    if error:
        envelope["error"] = error
    print(json.dumps(envelope))
    sys.exit(0 if ok else 1)


def validate(state, config):
    space = state["space"]
    missing = [k for k in space if k not in config]
    extra = [k for k in config if k not in space]
    if missing:
        raise ValueError(f"missing parameters: {missing}")
    if extra:
        raise ValueError(f"unknown parameters: {extra}")
    for k, (lo, hi) in space.items():
        if not (lo <= config[k] <= hi):
            raise ValueError(f"{k}={config[k]} is outside [{lo}, {hi}]")


def same_config(c1, c2):
    return set(c1) == set(c2) and all(abs(c1[k] - c2[k]) < 1e-9 for k in c1)


def objective_info(state):
    name = next(iter(state["objectives"]))
    return name, state["objectives"][name]


def cmd_create(a):
    if os.path.exists(STATE) and not a.force:
        out("create", ok=False, error=f"{STATE} already exists; use --force to overwrite")
    state = {
        "space": json.loads(a.space),
        "objectives": json.loads(a.objectives),
        "constraints": json.loads(a.constraints),
        "acqf": a.acqf,
        "trials": [],
        "created": time.time(),
    }
    save(state)
    out("create", {"state": STATE, "n_params": len(state["space"]), "acqf": a.acqf})


def cmd_status(a):
    s = load()
    trials = s["trials"]
    observed = [t for t in trials if t["status"] == "observed"]
    pending = [t for t in trials if t["status"] == "pending"]
    out("status", {
        "n_trials": len(trials),
        "n_observed": len(observed),
        "n_pending": len(pending),
        "n_params": len(s["space"]),
        "acqf": s["acqf"],
    })


def cmd_submit(a):
    s = load()
    config = json.loads(a.config)
    validate(s, config)
    trial = {"id": len(s["trials"]), "config": config, "metrics": None,
             "status": "pending", "t": time.time()}
    s["trials"].append(trial)
    save(s)
    out("submit", {"trial_id": trial["id"], "status": "pending"})


def cmd_observe(a):
    s = load()
    config = json.loads(a.config)
    metrics = json.loads(a.metrics)
    validate(s, config)
    for name in s["objectives"]:
        if name not in metrics:
            raise ValueError(f"metrics must include objective '{name}'")
    for t in s["trials"]:
        if t["status"] == "pending" and same_config(t["config"], config):
            t["metrics"] = metrics
            t["status"] = "observed"
            save(s)
            out("observe", {"trial_id": t["id"], "status": "observed"})
    trial = {"id": len(s["trials"]), "config": config, "metrics": metrics,
             "status": "observed", "t": time.time()}
    s["trials"].append(trial)
    save(s)
    out("observe", {"trial_id": trial["id"], "status": "observed"})


def cmd_trials(a):
    s = load()
    trials = s["trials"][-a.last:] if a.last else s["trials"]
    out("trials", {"n_total": len(s["trials"]), "trials": trials})


def cmd_incumbent(a):
    s = load()
    name, direction = objective_info(s)
    observed = [t for t in s["trials"] if t["status"] == "observed"]
    if not observed:
        out("incumbent", {"incumbent": None})
    pick = min if direction == "min" else max
    best = pick(observed, key=lambda t: t["metrics"][name])
    out("incumbent", {"trial_id": best["id"], "config": best["config"],
                      "metrics": best["metrics"], "objective": name})


def main():
    p = argparse.ArgumentParser(prog="lenz")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("create")
    c.add_argument("--space", required=True)
    c.add_argument("--objectives", required=True)
    c.add_argument("--constraints", default="[]")
    c.add_argument("--acqf", default="noisy_logei")
    c.add_argument("--force", action="store_true")
    c.set_defaults(fn=cmd_create)

    sub.add_parser("status").set_defaults(fn=cmd_status)

    c = sub.add_parser("submit")
    c.add_argument("--config", required=True)
    c.set_defaults(fn=cmd_submit)

    c = sub.add_parser("observe")
    c.add_argument("--config", required=True)
    c.add_argument("--metrics", required=True)
    c.set_defaults(fn=cmd_observe)

    c = sub.add_parser("trials")
    c.add_argument("--last", type=int, default=0)
    c.set_defaults(fn=cmd_trials)

    sub.add_parser("incumbent").set_defaults(fn=cmd_incumbent)

    import lenz_suggest
    lenz_suggest.register(sub, load, out, objective_info)
    import lenz_probe
    lenz_probe.register(sub, load, out, objective_info)
    import lenz_config
    lenz_config.register(sub, load, save, out, objective_info)

    a = p.parse_args()
    try:
        a.fn(a)
    except SystemExit:
        raise
    except Exception as e:
        out(a.cmd, ok=False, error=f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    main()

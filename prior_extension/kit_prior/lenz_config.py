import json


def register(sub, load, save, out, objective_info):
    b = sub.add_parser("set-bounds")
    b.add_argument("--bounds", required=True)
    ac = sub.add_parser("set-acqf")
    ac.add_argument("--acqf", required=True)
    ac.add_argument("--beta", type=float, default=None)
    ob = sub.add_parser("set-objectives")
    ob.add_argument("--objectives", required=True)

    def cmd_bounds(a):
        s = load()
        new = json.loads(a.bounds)
        for k, (lo, hi) in new.items():
            if k not in s["space"]:
                raise ValueError(f"unknown parameter '{k}'")
            if not lo < hi:
                raise ValueError(f"bounds for {k} must satisfy low < high")
            s["space"][k] = [lo, hi]
        save(s)
        out("set-bounds", {"space": s["space"], "n_trials_kept": len(s["trials"])})

    def cmd_acqf(a):
        s = load()
        if a.acqf not in ("noisy_logei", "logei", "ucb"):
            raise ValueError("acqf must be one of: noisy_logei, logei, ucb")
        s["acqf"] = a.acqf
        if a.beta is not None:
            s["beta"] = a.beta
        save(s)
        out("set-acqf", {"acqf": s["acqf"], "beta": s.get("beta")})

    def cmd_objectives(a):
        s = load()
        new = json.loads(a.objectives)
        if len(new) != 1:
            raise ValueError("only single-objective problems are supported so far")
        for v in new.values():
            if v not in ("min", "max"):
                raise ValueError("each objective must be 'min' or 'max'")
        name = next(iter(new))
        missing = [t["id"] for t in s["trials"]
                   if t["status"] == "observed" and name not in t["metrics"]]
        if missing:
            raise ValueError(f"observed trials {missing} have no metric '{name}'")
        s["objectives"] = new
        save(s)
        out("set-objectives", {"objectives": new})

    b.set_defaults(fn=cmd_bounds)
    ac.set_defaults(fn=cmd_acqf)
    ob.set_defaults(fn=cmd_objectives)

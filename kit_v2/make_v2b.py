"""Build lenz_v2b.py from lenz_v2.py: python make_v2b.py <lenz_v2.py> <out lenz_v2b.py>
Adds a fallback used only when optimize_acqf fails in a multi-objective / constrained step."""
import hashlib, sys
src = open(sys.argv[1]).read()
BASE_MD5 = "8ca0a3beaee40a5bef9a0c1d23340828"
got = hashlib.md5(open(sys.argv[1], "rb").read()).hexdigest()
if got != BASE_MD5:
    sys.exit("input md5 %s differs from expected %s" % (got, BASE_MD5))

# 1. build_multi gets an optional lower bound on the lengthscales
src = src.replace("def build_multi(s):", "def build_multi(s, ls_min=None):", 1)
i = src.index("def build_multi(s, ls_min=None):")
OLDK = "        kern = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=len(names)))"
NEWK = ("        lc = GreaterThan(ls_min) if ls_min else None\n"
        "        kern = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=len(names), lengthscale_constraint=lc))")
k = src.index(OLDK, i)
src = src[:k] + NEWK + src[k + len(OLDK):]
OLDI = "    from gpytorch.kernels import MaternKernel, ScaleKernel\n"
k = src.index(OLDI, i)
src = src[:k] + OLDI + "    from gpytorch.constraints import GreaterThan\n" + src[k + len(OLDI):]

# 2. fallback logging helper
HELP = '''def _note_fallback(state_path, kind, err):
    """Append one line to <state>.fallbacks so every fallback is countable afterwards."""
    try:
        with open(state_path + ".fallbacks", "a") as fh:
            fh.write("%s: %s\\n" % (kind, str(err).replace("\\n", " ")[:200]))
    except Exception:
        pass


'''
k = src.index("def cmd_suggest(a):")
src = src[:k] + HELP + src[k:]

# 3. optimizer call with fallback
OLDO = '''        cand, v = optimize_acqf(acq, bounds=torch.stack([ulo, uhi]), q=a.q, num_restarts=NUM_RESTARTS,
                                raw_samples=RAW_SAMPLES, sequential=a.q > 1,
                                fixed_features=fixed or None)
        vals = float(v.reshape(-1)[-1])
'''
NEWO = '''        def _opt(acq_):
            return optimize_acqf(acq_, bounds=torch.stack([ulo, uhi]), q=a.q, num_restarts=NUM_RESTARTS,
                                 raw_samples=RAW_SAMPLES, sequential=a.q > 1,
                                 fixed_features=fixed or None)
        try:
            cand, v = _opt(acq)
            vals = float(v.reshape(-1)[-1])
        except Exception as e1:
            _note_fallback(a.state, "first_attempt_failed", e1)
            try:
                if not (moo or s.get("constraints")):
                    raise e1
                ctx2 = build_multi(s, ls_min=0.05)        # retry with lengthscales bounded below
                acq2, label = build_acq_v2(s, ctx2, name, Xp)
                cand, v = _opt(acq2)
                vals = float(v.reshape(-1)[-1])
                reason = "model_ls_min_fallback"
                _note_fallback(a.state, "ls_min_retry_ok", "")
            except Exception as e2:
                _note_fallback(a.state, "sobol_fallback", e2)
                eng = SobolEngine(d, scramble=True, seed=sobol_seed())
                eng.fast_forward(n_trials)
                cand = ulo + eng.draw(a.q).to(dt) * (uhi - ulo)
                method, label, reason, vals = "sobol", "sobol", "fallback_sobol", None
'''
assert OLDO in src
src = src.replace(OLDO, NEWO, 1)
OLDD = "(seed LENZ_SEED or 42); optimizer 20 restarts / 1024 raw samples.\n"
NEWD = OLDD + ("v2b: if the acquisition optimizer fails in a multi-objective/constrained step, retry once with the\n"
               "lengthscales bounded below by 0.05, then fall back to a Sobol point; each fallback is logged\n"
               "to <state>.fallbacks. Steps that succeed are unchanged.\n")
assert OLDD in src
src = src.replace(OLDD, NEWD, 1)
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2], len(src.splitlines()), "lines")

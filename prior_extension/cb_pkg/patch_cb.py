"""Build src_cb/ and kit_cb/ (constrained + bi-objective agent runs). Writes nothing unless every expected
line is found. Run from ~/abo_replication with the package in ./cb_pkg:  python patch_cb.py
Reads src_prior, kit_prior, kit_v2/lenz_v3.py, prompts/SYSTEM.md. Creates src_cb, kit_cb, two prompt files.
Touches nothing else (never src/, kit/, src_prior/, kit_prior/)."""
import hashlib, os, shutil, sys
B = os.path.expanduser("~/abo_replication")
P = B + "/cb_pkg/"
def need(path):
    if not os.path.exists(path): sys.exit("ABORT missing " + path)
for p in ("src_prior/run_agent.py", "src_prior/sandbox.py", "src_prior/benchmarks.py", "src_prior/oracle_server.py",
          "kit_prior/bin/lenz", "kit_prior/bin/evaluate", "kit_prior/evaluate.py", "kit_v2/lenz_v3.py", "prompts/SYSTEM.md"):
    need(B + "/" + p)
for f in ("cbfun.py", "oracle_server_cb.py", "LENZ_REF_CB.md"):
    need(P + f)
if os.path.exists(B + "/src_cb") or os.path.exists(B + "/kit_cb"):
    sys.exit("ABORT src_cb or kit_cb already exists (remove them first)")
md5 = hashlib.md5(open(B + "/kit_v2/lenz_v3.py", "rb").read()).hexdigest()
if md5 != "7e96e833096a000f4e04e3dd7c4c3b3f": sys.exit("ABORT lenz_v3.py checksum differs: " + md5)
edits = {}
def get(p): return edits[p] if p in edits else open(p).read()
def sub(p, old, new, count=1):
    s = get(p); n = s.count(old)
    if n != count: sys.exit("ABORT %s: expected %d x %r, found %d (nothing written)" % (os.path.basename(p), count, old[:70], n))
    edits[p] = s.replace(old, new)
S, K, Pr = B + "/src_cb/", B + "/kit_cb/", B + "/prompts/"
SRC0 = B + "/src_prior/"
# plan edits against the src_prior copies, write into src_cb
def planned(name, old, new, count=1):
    edits.setdefault(S + name, open(SRC0 + name).read())
    sub(S + name, old, new, count)
planned("run_agent.py", 'sys.path.insert(0, BASE + "/src_prior")', 'sys.path.insert(0, BASE + "/src_cb")')
planned("run_agent.py", "    task = rxfun.task_text(name, budget)",
        "    task = rxfun.task_text(name, budget)\nimport cbfun\nif name in cbfun.NAMES:\n    task = cbfun.task_text(name, budget)")
planned("sandbox.py", 'KIT = f"{BASE}/kit_prior"', 'KIT = f"{BASE}/kit_cb"')
edits[S + "benchmarks.py"] = open(SRC0 + "benchmarks.py").read() + '''

# ---- constrained Hartmann-6 and bi-objective GP samples (agent runs); values come from cbfun via the oracle ----
import cbfun as _cbfun
for _n, (_d, _b) in _cbfun.NAMES.items():
    PROBLEMS[_n] = dict(dim=_d, budget=_b, f=None, opt_x=np.zeros(_d), opt_f=0.0)
_orig_problem_shift2 = problem_shift


def problem_shift(name, seed):
    if name in _cbfun.NAMES:
        return None
    return _orig_problem_shift2(name, seed)
'''
# lenz for the kit: lenz_v3 + observe without a prior submit (as the old kit allowed)
L = B + "/kit_v2/lenz_v3.py"
edits[K + "lenz.py"] = open(L).read()
sub(K + "lenz.py", '''    if match is None:
        pend = [t["config"] for t in in_flight(s)]
        raise LenzError("config matches no submitted in-flight point; nothing was recorded. "
                        "submit it first, or use submit --config --metrics. "
                        f"Outstanding in-flight configs: {json.dumps(pend)}")
    match["metrics"], match["status"] = metrics, "observed"''',
'''    if match is None:
        match = {"id": len(s["trials"]), "config": config, "metrics": None,
                 "status": "in_flight", "t": time.time()}
        s["trials"].append(match)
    match["metrics"], match["status"] = metrics, "observed"''')
# system prompt: the lenz suggest example output nests the point under "config"
SY = Pr + "SYSTEM_CB.md"
edits[SY] = open(Pr + "SYSTEM.md").read()
sub(SY, '-> {"ok": true, "result": {"candidates": [{"x0": 0.31, "x1": 0.72}]}}',
        '-> {"ok": true, "result": {"candidates": [{"config": {"x0": 0.31, "x1": 0.72}}]}}')
sub(SY, "\n\nEXAMPLE of one cycle",
        "\n- Put every metric that evaluate returns into lenz observe --metrics (for example f and c, or f1 and f2).\n\nEXAMPLE of one cycle")
# all checks passed: write
shutil.copytree(SRC0, S[:-1], ignore=shutil.ignore_patterns("__pycache__"))
os.makedirs(K + "bin")
for f in ("bin/lenz", "bin/evaluate", "evaluate.py"):
    shutil.copy(B + "/kit_prior/" + f, K + f)
for f in ("bin/lenz", "bin/evaluate"):
    os.chmod(K + f, 0o700)
for p, t in edits.items():
    open(p, "w").write(t)
shutil.copy(P + "oracle_server_cb.py", S + "oracle_server.py")
shutil.copy(P + "cbfun.py", S + "cbfun.py")
shutil.copy(P + "LENZ_REF_CB.md", Pr + "LENZ_REF_CB.md")
print("built: src_cb kit_cb prompts/SYSTEM_CB.md prompts/LENZ_REF_CB.md")

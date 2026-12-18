"""Agent loop using the PAPER's Sara prompt (App. F) + lenz reference (App. G) + paper-style lenz CLI.

Usage: python run_agent_paper.py <problem> <seed> <max_turns>
Env: AGENT_MODEL, RUN_TAG (default 'paper'), HIST_WINDOW (20), MAX_NEW (800), PYTORCH_CUDA_ALLOC_CONF
Reads only files under ~/abo_replication. Writes results/agent{TAG}_{name}_seed{N}.json (+_transcript.jsonl).
"""
import os
import sys
import re
import json
import time
import shutil
import shlex

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
BASE = "/users/1/mahad082/abo_replication"
sys.path.insert(0, BASE + "/src")
import torch
torch.backends.cuda.enable_cudnn_sdp(False)
from transformers import AutoTokenizer, AutoModelForCausalLM
from benchmarks import PROBLEMS
from oracle_server import Oracle
import sandbox
sandbox.KIT = BASE + "/kit_paper"      # paper-style lenz lives here; old kit untouched
from sandbox import run

import transformers.models.qwen2.modeling_qwen2 as _mq


def _chunked_attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """Same math as eager attention, but 256 queries at a time (small memory)."""
    k = _mq.repeat_kv(key, module.num_key_value_groups)
    v = _mq.repeat_kv(value, module.num_key_value_groups)
    outs = []
    for s0 in range(0, query.shape[2], 256):
        q = query[:, :, s0:s0 + 256]
        w = torch.matmul(q, k.transpose(2, 3)) * scaling
        if attention_mask is not None:
            w = w + attention_mask[:, :, s0:s0 + 256, :k.shape[-2]]
        w = torch.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
        outs.append(torch.matmul(w, v))
    o = torch.cat(outs, dim=2).transpose(1, 2).contiguous()
    return o, None


_mq.eager_attention_forward = _chunked_attn

TAG = os.environ.get("RUN_TAG", "paper")
name = sys.argv[1]
seed = int(sys.argv[2])
max_turns = int(sys.argv[3]) if len(sys.argv) > 3 else 520
dim = PROBLEMS[name]["dim"]
budget = PROBLEMS[name]["budget"]
FENCE = chr(96) * 3
BLOCK = re.compile(FENCE + r"(?:bash|sh)?\s*\n(.*?)" + FENCE, re.DOTALL)

work = f"{BASE}/scratch/agent{TAG}_{name}_seed{seed}"
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work)

params = ", ".join(f"x{i}" for i in range(dim))
task = (
    "## YOUR TASK\n"
    f"Minimize the black-box function f over {dim} continuous parameters ({params}), each with "
    "range [0, 1] (lower 0, upper 1, no step, no log scale).\n"
    "- Objective: metric `f`, minimize. There are no constraints and nothing else to trade off.\n"
    "- The function is a synthetic black box: no prior knowledge about it is available. Do not look "
    "for its implementation.\n"
    "- Evaluation command: `evaluate '<config-json>'`, e.g. evaluate '{\"x0\": 0.3, \"x1\": 0.7, ...}' "
    "(all parameters). It prints JSON with `metrics.f` and the remaining budget. Never invent a value.\n"
    f"- Total budget: {budget} evaluations, run sequentially (one at a time). Evaluations beyond the "
    "budget fail.\n"
    "- Keep the lenz state at ./state.json and pass --state ./state.json to every lenz call.\n"
)
footer = (
    "\n\n## ENVIRONMENT (harness)\n"
    "You act through a bash tool. Each turn: a short reasoning paragraph, then exactly ONE bash block "
    "(a fenced block opened with the word bash). One command per block - do not chain commands with "
    "&&, ; or pipes. You will see the command's output next. Never write more than one block.\n"
    "Spend the whole budget unless a stopping condition applies. When the budget is spent and you have "
    "reported the final incumbent, reply with the single word DONE.\n"
)
system = (open(f"{BASE}/prompts/SYSTEM_PAPER.md").read() + "\n\n"
          + open(f"{BASE}/prompts/LENZ_REF_PAPER.md").read() + "\n\n" + task + footer)

oracle = Oracle(name, seed, work + "/.oracle.sock", budget=budget)
oracle.start()

path = os.environ.get("AGENT_MODEL", f"{BASE}/models/qwen2.5-7b-instruct")
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(
    path, dtype=torch.bfloat16, attn_implementation=os.environ.get("ATTN", "eager")).to("cuda")
torch.manual_seed(seed)


def generate(messages):
    inputs = tok.apply_chat_template(messages, add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True).to("cuda")
    out = model.generate(**inputs, max_new_tokens=int(os.environ.get("MAX_NEW", "800")),
                         do_sample=True, temperature=0.3, top_p=0.9)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def norm(cfg):
    return json.dumps({k: float(v) for k, v in sorted(cfg.items())})


evals_seen = {}


def check_record(cmd):
    """Integrity guard: a recorded result (observe, or submit --metrics) must equal a real evaluate result."""
    is_obs = cmd.startswith("lenz observe")
    is_sub = cmd.startswith("lenz submit") and "--metrics" in cmd
    if not (is_obs or is_sub):
        return None
    try:
        t = shlex.split(cmd)
        cfg = json.loads(t[t.index("--config") + 1])
        f = json.loads(t[t.index("--metrics") + 1])["f"]
        key = norm(cfg)
    except Exception:
        return ('{"ok": false, "error": "REJECTED: could not parse --config / --metrics JSON '
                '(run it as its own command, metrics must include f)"}')
    if key not in evals_seen or abs(evals_seen[key] - f) > 1e-9 * max(1.0, abs(f)):
        return ('{"ok": false, "error": "REJECTED: this config and f do not match any evaluate result. '
                'Run evaluate first, then copy its f exactly."}')
    return None


def note_eval(cmd, out):
    if not cmd.startswith("evaluate"):
        return
    try:
        cfg = json.loads(shlex.split(cmd)[1])
        r = json.loads(out.strip().splitlines()[-1])
        if r.get("ok"):
            evals_seen[norm(cfg)] = r["result"]["metrics"]["f"]
    except Exception:
        pass


log_path = f"{BASE}/results/agent{TAG}_{name}_seed{seed}_transcript.jsonl"
log = open(log_path, "w")
history = [{"role": "user", "content": "Begin. Follow your system instructions and the task description."}]
start = time.time()
grace = 0
lenz_seed = 100 * seed
for turn in range(max_turns):
    window = history[-int(os.environ.get("HIST_WINDOW", "20")):]
    if window[0]["role"] == "assistant":
        window = window[1:]
    reply = generate([{"role": "system", "content": system}] + window)
    history.append({"role": "assistant", "content": reply})
    m = BLOCK.search(reply)
    cmd = None
    if m:
        cmd = m.group(1).strip()
        bad = check_record(cmd)
        if bad:
            code, out = 1, bad
        else:
            code, out = run(work, f"export LENZ_SEED={lenz_seed}; {cmd}")
            note_eval(cmd, out)
        feedback = f"[exit {code}]\n{out[:1500]}"
    elif "DONE" in reply and oracle.count >= budget:
        log.write(json.dumps({"turn": turn + 1, "reply": reply}) + "\n")
        break
    elif "DONE" in reply:
        feedback = f"Budget remains: {budget - oracle.count} evaluations left. Continue."
    else:
        feedback = "No bash block found. Reply with a short reasoning line and exactly ONE bash block."
    history.append({"role": "user", "content": feedback})
    log.write(json.dumps({"turn": turn + 1, "reply": reply, "cmd": cmd,
                          "feedback": feedback}) + "\n")
    log.flush()
    print(f"turn {turn + 1} evals {oracle.count}/{budget} cmd: {(cmd or '-')[:100]!r}", flush=True)
    if oracle.count >= budget:
        grace += 1
        if grace > 3:
            break

res = {"problem": name, "seed": seed, "curve": list(oracle.curve),
       "n_eval": oracle.count, "turns": turn + 1, "seconds": time.time() - start}
out_path = f"{BASE}/results/agent{TAG}_{name}_seed{seed}.json"
with open(out_path, "w") as f:
    json.dump(res, f)
final = res["curve"][-1] if res["curve"] else None
print("done:", name, "seed", seed, "evals", oracle.count, "final regret", final,
      "saved to", out_path)

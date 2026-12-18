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
sys.path.insert(0, BASE + "/src_cb")
import torch
torch.backends.cuda.enable_cudnn_sdp(False)
from transformers import AutoTokenizer, AutoModelForCausalLM
from benchmarks import PROBLEMS
from oracle_server import Oracle
from sandbox import run

TAG = os.environ.get("RUN_TAG", "")
name = sys.argv[1]
seed = int(sys.argv[2])
max_turns = int(sys.argv[3]) if len(sys.argv) > 3 else 250
dim = PROBLEMS[name]["dim"]
budget = PROBLEMS[name]["budget"]
FENCE = chr(96) * 3
BLOCK = re.compile(FENCE + r"(?:bash|sh)?\s*\n(.*?)" + FENCE, re.DOTALL)

work = f"{BASE}/scratch_prior/agent{TAG}_{name}_seed{seed}"
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work)
REF = f"{BASE}/prompts/" + os.environ.get("REF_FILE", "LENZ_REF.md")
shutil.copy(REF, work + "/LENZ_REF.md")
system = (open(f"{BASE}/prompts/" + os.environ.get("SYS_FILE", "SYSTEM.md")).read() + "\n\n"
          + open(REF).read())
task = (f"The function has {dim} parameters x0..x{dim - 1}, each in [0, 1]. "
        f"Your evaluation budget is {budget}. Minimize f. Begin.")
if name.startswith("rx_"):
    import rxfun
    task = rxfun.task_text(name, budget)
import cbfun
if name in cbfun.NAMES:
    task = cbfun.task_text(name, budget)

system = system.replace("--seed 0", f"--seed {100 * seed}").replace("--seed 7", f"--seed {100 * seed + 7}")
oracle = Oracle(name, seed, work + "/.oracle.sock", budget=budget)
oracle.start()

path = os.environ.get("AGENT_MODEL", f"{BASE}/models/qwen2.5-7b-instruct")
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(
    path, dtype=torch.bfloat16, attn_implementation="eager").to("cuda")
torch.manual_seed(seed)


def generate(messages):
    inputs = tok.apply_chat_template(messages, add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True).to("cuda")
    out = model.generate(**inputs, max_new_tokens=int(os.environ.get("MAX_NEW", "300")), do_sample=True,
                         temperature=0.3, top_p=0.9)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)



evals_seen = {}


def check_observe(cmd):
    if 'lenz observe' not in cmd:
        return None
    if not cmd.startswith('lenz observe'):
        return 'REJECTED: run lenz observe as its own command, not chained with others.'
    try:
        tok = shlex.split(cmd)
        cfg = json.loads(tok[tok.index('--config') + 1])
        f = {k: float(v) for k, v in json.loads(tok[tok.index('--metrics') + 1]).items()}
    except Exception:
        return 'REJECTED: could not parse --config / --metrics JSON.'
    key = json.dumps(cfg, sort_keys=True)
    seen = evals_seen.get(key)
    if seen is None or set(f) != set(seen) or any(abs(seen[k] - f[k]) > 1e-9 * max(1.0, abs(f[k])) for k in seen):
        return 'REJECTED: this config and its metrics do not match any evaluate result. Run evaluate first, then copy every metric exactly.'
    return None


def note_eval(cmd, out):
    if not cmd.startswith('evaluate'):
        return
    try:
        cfg = json.loads(shlex.split(cmd)[1])
        r = json.loads(out.strip().splitlines()[-1])
        if r.get('ok'):
            evals_seen[json.dumps(cfg, sort_keys=True)] = {k: float(v) for k, v in r['result']['metrics'].items()}
    except Exception:
        pass


log_path = f"{BASE}/results_prior/agent{TAG}_{name}_seed{seed}_transcript.jsonl"
log = open(log_path, "w")
history = [{"role": "user", "content": task}]
start = time.time()
grace = 0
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
        bad = check_observe(cmd)
        if bad:
            code, out = 1, bad
        else:
            code, out = run(work, cmd)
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
    print(f"turn {turn + 1} evals {oracle.count}/{budget} cmd: {(cmd or '-')[:100]!r}",
          flush=True)
    if oracle.count >= budget:
        grace += 1
        if grace > 3:
            break

res = {"problem": name, "seed": seed, "curve": list(oracle.curve),
       "n_eval": oracle.count, "turns": turn + 1, "seconds": time.time() - start}
out_path = f"{BASE}/results_prior/agent{TAG}_{name}_seed{seed}.json"
with open(out_path, "w") as f:
    json.dump(res, f)
final = res["curve"][-1] if res["curve"] else None
print("done:", name, "seed", seed, "evals", oracle.count, "final regret", final,
      "saved to", out_path)

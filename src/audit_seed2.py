import json, re, collections
R = "/users/1/mahad082/abo_replication/results/"
rows = [json.loads(l) for l in open(R + "agentpaper_hartmann6_seed2_transcript.jsonl")]
sug = []; c = collections.Counter(); ev = {}; cur = []; b = 9
for r in rows:
    k = r.get("cmd") or ""; fb = r.get("feedback", "")
    if k.startswith("evaluate"):
        try:
            cfg = json.loads(k.split(None, 1)[1].strip("'"))
            o = json.loads(fb.split("\n", 1)[1].strip().splitlines()[-1])
            f = o["result"]["metrics"]["f"]
            ev[json.dumps(cfg, sort_keys=True)] = f
            b = min(b, f); cur.append(b + 3.32237)
            hit = any(all(abs(cfg[q] - s[q]) < 2e-3 for q in cfg) for s in sug)
            c["from_suggest" if hit else "own_point"] += 1
        except Exception:
            pass
    elif k.startswith("lenz suggest"):
        try:
            sug = [x["config"] for x in json.loads(fb.split("\n", 1)[1].strip().splitlines()[0])["result"]["candidates"]]
        except Exception:
            pass
    elif k.startswith("lenz") and len(k.split()) > 1:
        c["cmd_" + k.split()[1]] += 1
bad = tot = 0
for r in rows:
    if "REJECTED" in r.get("feedback", ""):
        continue
    for ln in (r.get("cmd") or "").split("\n"):
        if "lenz observe" in ln or ("lenz submit" in ln and "--metrics" in ln):
            m = re.search(r"--config '(\{.*?\})'", ln)
            f = re.search(r"--metrics '(\{.*?\})'", ln)
            if m and f:
                tot += 1
                kk = json.dumps(json.loads(m.group(1)), sort_keys=True)
                v = json.loads(f.group(1)).get("f")
                if kk not in ev or abs(ev[kk] - v) > 1e-6 * max(1, abs(v)):
                    bad += 1
print(dict(c))
print("rejected turns", [r["turn"] for r in rows if "REJECTED" in r.get("feedback", "")])
print("audit: real", len(ev), "recorded", tot, "mismatched", bad)
print("regret at 10/25/50/75/100", [round(cur[i - 1], 4) for i in (10, 25, 50, 75, 100) if i <= len(cur)])

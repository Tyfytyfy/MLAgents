import json, collections
c = collections.Counter(); n = collections.Counter(); ex = []
valid = {}
for name in ("plans", "loops", "orders"):
    for l in open(f"/home/USER/MLAgents/results/worldcist/main_merged/{name}.jsonl"):
        try: r = json.loads(l)
        except ValueError: continue
        valid[tuple(r["key"])] = r.get("attempt", 0)
for l in open("/home/USER/MLAgents/results/worldcist/main_merged/events.jsonl"):
    try: e = json.loads(l)
    except ValueError: continue
    if valid.get(tuple(e.get("key") or ())) != e.get("attempt", 0): continue
    m = e["model"] + ("+think" if e.get("reasoning") not in (None, "", "none") else "")
    i, ch = e.get("input_tokens") or 0, e.get("prompt_chars") or 0
    n[m] += 1
    if i and ch / i > 6:
        c[(m, e["role"])] += 1; ex.append((m, e["role"], ch, i, e.get("key")))
for k, v in sorted(c.items()): print(k, v)
print({m: n[m] for m in n})
runs = collections.Counter((x[0], tuple(x[4][:5])) for x in ex)
print("przebiegi z obcięciem na model:", collections.Counter(m for m, _ in runs))
for x in ex[:6]: print(x)

import json, collections
r = collections.defaultdict(list)
for l in open("/home/USER/MLAgents/results/worldcist/main_merged/events.jsonl"):
    try: e = json.loads(l)
    except ValueError: continue
    i, c = e.get("input_tokens") or 0, e.get("prompt_chars") or 0
    if i and c > 20000:
        r[e["model"]].append((c / i, c, i))
for m, v in sorted(r.items()):
    v.sort()
    print(m, "n", len(v), "chars/token min/median/max", round(v[0][0], 2), round(v[len(v)//2][0], 2), round(v[-1][0], 2), "max chars", max(x[1] for x in v), "at max ratio", v[-1][1:])

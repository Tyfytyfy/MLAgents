import json, collections
mx = collections.defaultdict(int); near = collections.Counter(); calls = collections.Counter(); tot = collections.Counter()
keys = set()
for f in ("main_merged",):
    for l in open(f"/home/USER/MLAgents/results/worldcist/{f}/events.jsonl"):
        try: e = json.loads(l)
        except ValueError: continue
        m = e["model"] + ("+think" if e.get("reasoning") not in (None, "", "none") else "")
        k = (m, e["role"]); i = e.get("input_tokens") or 0; o = e.get("output_tokens") or 0
        calls[k] += 1; mx[k] = max(mx[k], i)
        if i >= 30000: near[k] += 1
        if i + o >= 32000: tot[k] += 1
        keys |= set(e)
print(sorted(keys))
for k in sorted(calls):
    print(f"{k[0]:25s} {k[1]:22s} calls {calls[k]:5d} max_in {mx[k]:6d} in>=30k {near[k]:3d} in+out>=32k {tot[k]:3d}")

import json, difflib, sys
B = "/home/USER/MLAgents/results/worldcist/"
out = []
for r in json.load(open(sys.argv[1])):
    d = B + r["dir"]
    a = open(f"{d}/code_{r['leader']}.py").read(); b = open(f"{d}/code_{r['it']}_{r['rev']}.py").read()
    strip = lambda t: [l for l in t.splitlines() if l.strip() and not l.strip().startswith("#")]
    diff = list(difflib.unified_diff(strip(a), strip(b), "leader.py", "new.py", lineterm="", n=2))[2:]
    if len(diff) > 150: diff = diff[:150] + [f"... ({len(diff)-150} more diff lines truncated)"]
    out.append(f"## Case {r['id']}\nRequested action: `{r['req']}`\n\n```diff\n" + "\n".join(x[:200] for x in diff) + "\n```\n")
print("\n".join(out))

import json, difflib, re, sys
B = "/home/USER/MLAgents/results/worldcist/"
for r in json.load(open(sys.argv[1])):
    d = B + r["dir"]
    a = open(f"{d}/code_{r['leader']}.py").read(); b = open(f"{d}/code_{r['it']}_{r['rev']}.py").read()
    strip = lambda t: [l for l in t.splitlines() if l.strip() and not l.strip().startswith("#")]
    diff = [l for l in difflib.unified_diff(strip(a), strip(b), lineterm="", n=0) if l[:1] in "+-" and not l.startswith(("+++", "---"))]
    print(f"\n### {r['req']} regex={r['regex']} ast={r.get('ast')} :: {r['dir'].split('/')[2:4]}")
    print("\n".join(x[:150] for x in diff[:25]))

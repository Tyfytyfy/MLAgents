import json, collections
rows = [json.loads(l) for l in open("/home/USER/MLAgents/results/worldcist/main_merged/loops.jsonl")]
req = collections.Counter(); ok = collections.Counter(); n = collections.Counter(); unk = collections.Counter()
byc_ok = collections.Counter(); byc_n = collections.Counter(); byc_unk = collections.Counter()
for r in rows:
    coder = r["key"][1]
    last = {}
    for c in r.get("compliance") or []:
        last[c["iteration"]] = c            # zgodność iteracji = ostatnia rewizja
    for it, c in last.items():
        a = c["requested"]
        if a is None: continue
        req[a] += 1
        if c["compliant"] is None:
            unk[a] += 1; byc_unk[coder] += 1; continue
        n[a] += 1; ok[a] += bool(c["compliant"]); byc_n[coder] += 1; byc_ok[coder] += bool(c["compliant"])
tot = sum(req.values())
print("akcja | ile razy wybrana | udział | wykonana")
for a, v in req.most_common():
    print(f"{a:22s} {v:5d} {100*v/tot:5.1f}% {100*ok[a]/max(1,n[a]):5.1f}% (n={n[a]}, nieznane {unk[a]})")
print("razem", tot, "wykonane", round(100*sum(ok.values())/sum(n.values()),1))
print("wykonawca | zgodność")
for c in sorted(byc_n): print(f"{c:22s} {100*byc_ok[c]/byc_n[c]:5.1f}% (n={byc_n[c]}, nieznane {byc_unk[c]})")

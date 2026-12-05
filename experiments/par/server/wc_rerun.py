import json, glob, collections, sys
from mlagents.control.action_detector import detect_actions
B = "/app/results/worldcist/"
dirs = []
for f in glob.glob(B + "main/loops/*/*/*/*/compliance_log.jsonl"):
    p = f.split("/")
    if p[-4] == "north_mini_code_1.0" and p[-2].endswith("__s0"): continue
    dirs.append(f.rsplit("/", 1)[0])
dirs += [f.rsplit("/", 1)[0] for f in glob.glob(B + "main_north2/loops/*/*/*/*/compliance_log.jsonl") if f.split("/")[-2].endswith("__s0")]
def cat(req, ex):
    if ex is None: return "blad_parsowania"
    return "tylko zamowiona" if ex == {req} else "zamowiona+inne" if req in ex else "nic" if not ex else "cos innego"
rows = []
for d in sorted(dirs):
    trials = [json.loads(l) for l in open(d + "/trial_log.jsonl")] if glob.glob(d + "/trial_log.jsonl") else []
    last = {}
    for l in open(d + "/compliance_log.jsonl"):
        r = json.loads(l); last[r["iteration"]] = r
    for it, r in sorted(last.items()):
        if r["requested"] is None or r["compliant"] is None: continue
        cand = [t for t in trials if t.get("status") == "success" and t.get("accuracy") is not None and t["iteration"] < it]
        if not cand: continue
        best = max(cand, key=lambda t: t["accuracy"])
        lead = open(f"{d}/code_{best['iteration']}_{best['revision']}.py").read()
        new = open(f"{d}/code_{it}_{r['revision']}.py").read()
        ex = detect_actions(lead, new)
        rows.append(dict(dir=d.replace(B, ""), coder=d.split("/")[-4], it=it, rev=r["revision"],
                         leader=f"{best['iteration']}_{best['revision']}", req=r["requested"],
                         regex=sorted(r["executed"] or []), ast=sorted(ex) if ex is not None else None,
                         cat_regex=cat(r["requested"], set(r["executed"] or [])), cat_ast=cat(r["requested"], ex)))
json.dump(rows, sys.stdout)

import json, collections, statistics as st
D = "/home/USER/MLAgents/results/worldcist/main_merged/"
rows = [json.loads(l) for l in open(D + "loops.jsonl")]
res = {}
# --- akcje: przyrost accuracy wobec lidera
act = collections.defaultdict(lambda: {"n": 0, "ok": 0, "gains": [], "beat": 0, "gains_c": [], "gains_nc": []})
curve = collections.defaultdict(lambda: collections.defaultdict(list))   # coder -> it -> best-so-far
bestit = collections.defaultdict(collections.Counter)
first_acc = collections.defaultdict(list); final_acc = collections.defaultdict(list)
for r in rows:
    coder = r["key"][1]
    per = {}
    for it, a in r.get("trajectory") or []:
        if a is not None: per[it] = max(per.get(it, -1), a)
    comp = {}
    for c in r.get("compliance") or []: comp[c["iteration"]] = c
    best = None
    for it in range(8):
        if it in per and it >= 1 and best is not None and it in comp and comp[it]["requested"]:
            a = comp[it]["requested"]; g = per[it] - best
            d = act[a]; d["n"] += 1; d["gains"].append(g); d["beat"] += g > 1e-9
            if comp[it]["compliant"] is True: d["gains_c"].append(g)
            elif comp[it]["compliant"] is False: d["gains_nc"].append(g)
        if it in per: best = per[it] if best is None else max(best, per[it])
        if best is not None: curve[coder][it].append(best)
    if r.get("best_iteration") is not None: bestit[coder][r["best_iteration"]] += 1
    if per: first_acc[coder].append(per[min(per)]); final_acc[coder].append(max(per.values()))
m = lambda x: round(st.mean(x), 4) if x else None
res["akcje"] = {a: {"wykonane_rundy_z_wynikiem": d["n"], "sredni_przyrost": m(d["gains"]), "mediana": round(st.median(d["gains"]), 4) if d["gains"] else None,
                   "bije_lidera": round(d["beat"] / d["n"], 3) if d["n"] else None,
                   "przyrost_gdy_zgodna": m(d["gains_c"]), "n_zgodna": len(d["gains_c"]), "przyrost_gdy_niezgodna": m(d["gains_nc"]), "n_niezgodna": len(d["gains_nc"])}
                for a, d in act.items()}
res["krzywa_best_so_far"] = {c: {it: [m(v), len(v)] for it, v in sorted(d.items())} for c, d in curve.items()}
res["najlepsza_iteracja"] = {c: dict(sorted(v.items())) for c, v in bestit.items()}
res["cv_acc_pierwsza_vs_najlepsza"] = {c: [m(first_acc[c]), m(final_acc[c]), len(final_acc[c])] for c in first_acc}
# --- holdout: accuracy, bal acc, macro F1 per wykonawca i planista
h = [json.loads(l) for l in open(D + "holdout_loops.jsonl")]
ag = collections.defaultdict(lambda: collections.defaultdict(list))
for x in h:
    if not x.get("holdout_ok") or x.get("violation") is True: continue
    k = x["key"]
    for role, mname in (("wykonawca", k[1]), ("planista", k[0])):
        for met in ("accuracy", "balanced_accuracy", "macro_f1"):
            ag[(role, mname)][met].append(x[met])
res["holdout_przezyle"] = {f"{r}|{n}": {met: m(v) for met, v in d.items()} | {"n": len(d["accuracy"])} for (r, n), d in sorted(ag.items())}
b = json.load(open(D + "baseline.json"))
res["sonda_przyklad"] = str(b)[:300]
print(json.dumps(res, indent=1, ensure_ascii=False))

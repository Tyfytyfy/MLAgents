import json, glob, collections
B = "/home/USER/MLAgents/results/worldcist/"
files = []
for f in glob.glob(B + "main/loops/*/*/*/*/compliance_log.jsonl"):
    p = f.split("/")
    if p[-4] == "north_mini_code_1.0" and p[-2].endswith("__s0"):
        continue                      # North fold 1 z powtórki
    files.append(f)
files += [f for f in glob.glob(B + "main_north2/loops/*/*/*/*/compliance_log.jsonl") if f.split("/")[-2].endswith("__s0")]
cat = collections.Counter(); bycoder = collections.defaultdict(collections.Counter); extra = collections.Counter(); nchg = collections.Counter()
for f in files:
    coder = f.split("/")[-4]
    last = {}
    for l in open(f):
        r = json.loads(l); last[r["iteration"]] = r
    for it, r in last.items():
        if r["requested"] is None or r["compliant"] is None: continue
        ex = set(r["executed"] or []); req = r["requested"]
        if req in ex and ex == {req}: c = "tylko zamówiona"
        elif req in ex: c = "zamówiona + inne"; extra[len(ex) - 1] += 1
        elif not ex: c = "nic się nie zmieniło"
        else: c = "zmienione coś innego"
        cat[c] += 1; bycoder[coder][c] += 1
        if c == "zmienione coś innego":
            for e in ex: nchg[(req, e)] += 1
print("pliki", len(files)); tot = sum(cat.values()); print("razem", tot)
for c, v in cat.most_common(): print(f"{c:25s} {v:5d} {100*v/tot:5.1f}%")
print("liczba dodatkowych zmian przy 'zamówiona + inne':", dict(sorted(extra.items())))
for co, d in sorted(bycoder.items()):
    t = sum(d.values()); print(co, t, {k: f"{100*v/t:.0f}%" for k, v in d.items()})
print("najczęstsze pomyłki (zamówiono -> zrobiono):", nchg.most_common(8))

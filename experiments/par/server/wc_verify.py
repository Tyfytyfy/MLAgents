import json, glob, random, difflib, collections, re, sys
from mlagents.control.strategy_contract import executed_actions
B = "/app/results/worldcist/"
SECT = ["IMPORTS","DATA_LOADING","FEATURE_ENGINEERING","DATA_SPLITTING","SCALING","ALGORITHM_SELECTION","HYPERPARAMETERS","MODEL_TRAINING","PREDICTION","FEATURE_IMPORTANCE"]
def sections(code):
    out = {}
    for s in SECT:
        m = re.search(rf"# === {s}_START ===\n(.*?)# === {s}_END ===", code, re.S)
        out[s] = m.group(1) if m else ""
    return out
norm = lambda t: re.sub(r"\s+", "", re.sub(r"#.*", "", t))
dirs = []
for f in glob.glob(B + "main/loops/*/*/*/*/compliance_log.jsonl"):
    p = f.split("/")
    if p[-4] == "north_mini_code_1.0" and p[-2].endswith("__s0"): continue
    dirs.append(f.rsplit("/", 1)[0])
dirs += [f.rsplit("/", 1)[0] for f in glob.glob(B + "main_north2/loops/*/*/*/*/compliance_log.jsonl") if f.split("/")[-2].endswith("__s0")]
recs = []; recon = collections.Counter()
for d in dirs:
    trials = [json.loads(l) for l in open(d + "/trial_log.jsonl")] if glob.glob(d + "/trial_log.jsonl") else []
    last = {}
    for l in open(d + "/compliance_log.jsonl"):
        r = json.loads(l); last[r["iteration"]] = r
    for it, r in sorted(last.items()):
        if r["requested"] is None or r["compliant"] is None or r.get("leader_iteration") is None: continue
        li = r["leader_iteration"]
        # lider: najlepsza accuracy wśród udanych prób przed tą iteracją (jak w pętli)
        cand = [t for t in trials if t.get("status") == "success" and t.get("accuracy") is not None and t["iteration"] < it]
        if not cand: recon["brak_kandydata"] += 1; continue
        best = max(cand, key=lambda t: t["accuracy"])
        try:
            lead = open(f"{d}/code_{best['iteration']}_{best['revision']}.py").read()
            new = open(f"{d}/code_{it}_{r['revision']}.py").read()
        except FileNotFoundError:
            recon["brak_pliku"] += 1; continue
        ex = set(executed_actions(lead, new)); logged = set(r["executed"] or [])
        recon["zgodne_z_logiem" if ex == logged else "rozne_od_logu"] += 1
        if ex != logged: continue          # do weryfikacji tylko rundy z wiernie odtworzonym liderem
        sl, sn = sections(lead), sections(new)
        changed = sorted(s for s in SECT if norm(sl[s]) != norm(sn[s]))
        req = r["requested"]
        cat = "tylko zamowiona" if ex == {req} else "zamowiona+inne" if req in ex else "nic" if not ex else "cos innego"
        recs.append(dict(dir=d.replace(B, ""), it=it, rev=r["revision"], leader=f"{best['iteration']}_{best['revision']}",
                         req=req, executed=sorted(ex), cat=cat, changed_sections=changed,
                         diff="".join(difflib.unified_diff(lead.splitlines(True), new.splitlines(True), "lider", "nowy", n=1))))
print(json.dumps(dict(recon)), file=sys.stderr)
# sekcje zmienione wg kategorii
sc = collections.defaultdict(collections.Counter); nsc = collections.Counter()
for x in recs:
    nsc[x["cat"]] += 1
    sc[x["cat"]][len(x["changed_sections"])] += 1
print(json.dumps({"n": len(recs), "kategorie": nsc, "liczba_zmienionych_sekcji": {k: dict(sorted(v.items())) for k, v in sc.items()}}, ensure_ascii=False), file=sys.stderr)
nic_text = sum(1 for x in recs if x["cat"] == "nic" and not x["changed_sections"])
print("nic i zero zmienionych sekcji:", nic_text, file=sys.stderr)
random.seed(0)
sample = []
for cat, k in (("tylko zamowiona", 8), ("zamowiona+inne", 8), ("cos innego", 8), ("nic", 6)):
    pool = [x for x in recs if x["cat"] == cat]
    sample += random.sample(pool, min(k, len(pool)))
json.dump(sample, sys.stdout, ensure_ascii=False)

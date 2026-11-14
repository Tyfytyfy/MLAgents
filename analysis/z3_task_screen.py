"""Przesiew zmiany zadania w powtórkach Z3 (dok. 19, 14.11.2026). Uruchamiać w results/controller_study."""
import json, glob, csv, re, os, collections
probe = {(r["dataset"], int(r["split_seed"])): int(r["n_selection"]) for r in csv.DictReader(open("z4_probe.csv"))}
nclass = {"GesturePhaseSegmentationProcessed": 5, "balance-scale": 3, "mfeat-fourier": 10,
          "steel-plates-fault": 7, "vehicle": 4}
out = collections.Counter(); flagged = []
for root in ("z3", "z3c"):
    for st in sorted(glob.glob(f"{root}/*/replay.jsonl")):
        name = os.path.basename(os.path.dirname(st))
        m = re.match(r"(.+)_s(\d+)_state(\d+)", name); d, s, k = m.group(1), int(m.group(2)), int(m.group(3))
        for line in open(st):
            r = json.loads(line)
            if not r.get("executed"):
                continue
            logs = glob.glob(os.path.join(root, name, "runs", f"{r['action']}_{r['index']}", "*", "trial_log.jsonl"))
            trials = [json.loads(l) for l in open(logs[0])] if logs else []
            tk = [t for t in trials if t.get("iteration") == r["iteration"] and t.get("status") == "success"]
            sup = (tk[-1].get("per_class") or {}).get("support") if tk else None
            if not sup:
                out[(root, "nierozstrzygniete", bool(r["improved"]))] += 1
                continue
            bad = sum(sup.values()) != probe[(d, s)] or len(sup) != nclass[d]
            out[(root, "zmiana" if bad else "ok", bool(r["improved"]))] += 1
            if bad:
                flagged.append((root, name, r["stage"], r["action"], r["index"], sum(sup.values()), len(sup), r["improved"], r.get("accuracy")))
for k, v in sorted(out.items()): print(k, v)
print("ZMIANY:", len(flagged))
for f in flagged[:40]: print(f)
json.dump(flagged, open("z3_screen_flagged.json", "w"))

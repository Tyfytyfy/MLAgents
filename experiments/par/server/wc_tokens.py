"""Tokeny wykonawcy na udany potok (WorldCIST, main_merged), 5.12.2026.
Licznik: tokeny wejścia i wyjścia z events.jsonl dla prób zapisanych jako wynik w loops.jsonl (bez planów i kontroli).
Mianownik: liczba przebiegów z potokiem ocenionym na holdoucie (s2), podana jako JSON {wykonawca: n} w argv[1]
(z results/worldcist_r2/analysis.json: suma po parach s2 * runs)."""
import json, sys, collections
ns2 = json.loads(sys.argv[1]); B = "/home/USER/MLAgents/results/worldcist/main_merged/"
valid = {tuple(json.loads(l)["key"]): json.loads(l).get("attempt", 0) for l in open(B + "loops.jsonl")}
tin, tout, runs = collections.Counter(), collections.Counter(), collections.defaultdict(set)
for l in open(B + "events.jsonl"):
    try:
        e = json.loads(l)
    except ValueError:
        continue
    k = tuple(e.get("key") or ())
    if k not in valid or e.get("attempt", 0) != valid[k]:
        continue
    m = e["model"] + ("+think" if e.get("reasoning") not in (None, "", "none") else "")
    tin[m] += e.get("input_tokens") or 0; tout[m] += e.get("output_tokens") or 0; runs[m].add(k)
for m in sorted(tin):
    print(m, "przebiegi", len(runs[m]), "we", tin[m], "wy", tout[m])

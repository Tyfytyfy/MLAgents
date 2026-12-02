"""Zgodność dwóch niezależnych ocen tych samych rund (κ Cohena) i ocena detektorów względem każdej z nich.

  python -m experiments.detector.rater_agreement --key par_automation/dane/slepa_probka_klucz.json \
      --first par_automation/dane/blind_A_labels.jsonl par_automation/dane/blind_B_labels.jsonl \
      --second par_automation/dane/blind_A_labels_2.jsonl par_automation/dane/blind_B_labels_2.jsonl
"""
import argparse
import json
from collections import Counter
from math import sqrt
from pathlib import Path

from experiments.detector.evaluate_blind import evaluate


def load(paths) -> dict[int, dict]:
    out = {}
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[int(r["id"])] = r
    return out


def kappa(a: list, b: list) -> float | None:
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return round((po - pe) / (1 - pe), 3) if pe < 1 else None


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if not n:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", type=Path, required=True)
    ap.add_argument("--first", nargs="+", required=True)
    ap.add_argument("--second", nargs="+", required=True)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    key = {r["id"]: r for r in json.loads(a.key.read_text(encoding="utf-8"))}
    f, s = load(a.first), load(a.second)
    ids = sorted(set(f) & set(s) & set(key))
    both = [i for i in ids if f[i]["requested_done"] != "unclear" and s[i]["requested_done"] != "unclear"]
    done1 = [f[i]["requested_done"] for i in both]
    done2 = [s[i]["requested_done"] for i in both]
    clean1 = [f[i]["requested_done"] == "yes" and set(f[i]["actions"]) == {key[i]["req"]} for i in both]
    clean2 = [s[i]["requested_done"] == "yes" and set(s[i]["actions"]) == {key[i]["req"]} for i in both]
    same_set = sum(set(f[i]["actions"]) == set(s[i]["actions"]) for i in both)
    agree = sum(x == y for x, y in zip(done1, done2))
    res = {"n_wspolne": len(ids), "n_rozstrzygniete_przez_obu": len(both),
           "wykonana": {"zgodnosc": round(agree / len(both), 3), "przedzial_wilsona": wilson(agree, len(both)),
                        "kappa": kappa(done1, done2)},
           "czysto": {"zgodnosc": round(sum(x == y for x, y in zip(clean1, clean2)) / len(both), 3),
                      "kappa": kappa(clean1, clean2)},
           "identyczny_zbior_akcji": round(same_set / len(both), 3),
           "rozbieznosci_wykonana": [i for i, x, y in zip(both, done1, done2) if x != y],
           "detektory_wobec_oceny_1": evaluate(list(key.values()), f),
           "detektory_wobec_oceny_2": evaluate(list(key.values()), s)}
    for name in ("detektory_wobec_oceny_1", "detektory_wobec_oceny_2"):
        for det in ("regex", "ast"):
            m = res[name][det]["macierz"]
            k, n = m["TP"] + m["TN"], sum(m.values())
            res[name][det]["przedzial_wilsona"] = wilson(k, n)
    out = json.dumps(res, indent=1, ensure_ascii=False)
    if a.json:
        a.json.write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()

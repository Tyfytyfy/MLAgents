"""Ocena detektorów wykonania akcji (regex ze strategy_contract a AST z action_detector) wobec ślepych ocen ręcznych.

Wejście: klucz próbki (rundy z wynikami obu detektorów) i pliki JSON Lines z ocenami {"id", "requested_done", "actions"}.
Wynik: zgodność co do wykonania zamówionej akcji, zgodność całego zbioru akcji, precyzja i czułość dla każdej akcji.

  python -m experiments.detector.evaluate_blind --key results/worldcist_r2/slepa_probka_klucz.json \
      --labels results/worldcist_r2/blind_A_labels.jsonl results/worldcist_r2/blind_B_labels.jsonl
"""
import argparse
import json
from collections import Counter
from pathlib import Path

ACTIONS = ["HYPERPARAMETERS", "ALGORITHM_SELECTION", "ensemble", "feature_selection", "derived_features",
           "scaling_method", "encoding_method", "class_balancing", "decision_rule"]


def evaluate(key: list[dict], labels: dict[int, dict]) -> dict:
    res = {}
    for det in ("regex", "ast"):
        c, tp, fp, fn, exact, n_set = Counter(), Counter(), Counter(), Counter(), 0, 0
        for r in key:
            lab = labels.get(r["id"])
            if not lab or lab["requested_done"] == "unclear" or r[det] is None:
                c["pominiete"] += 1
                continue
            truth_done = lab["requested_done"] == "yes"
            pred_done = r["req"] in r[det]
            c[("TP" if truth_done else "FP") if pred_done else ("FN" if truth_done else "TN")] += 1
            truth, pred = set(lab["actions"]), set(r[det])
            exact += truth == pred
            n_set += 1
            for a in ACTIONS:
                tp[a] += a in truth and a in pred
                fp[a] += a not in truth and a in pred
                fn[a] += a in truth and a not in pred
        n = c["TP"] + c["FP"] + c["FN"] + c["TN"]
        res[det] = {
            "n": n, "pominiete": c["pominiete"], "macierz": {k: c[k] for k in ("TP", "FP", "FN", "TN")},
            "trafnosc_wykonania": round((c["TP"] + c["TN"]) / n, 3) if n else None,
            "zgodnosc_prawdziwa": round((c["TP"] + c["FN"]) / n, 3) if n else None,
            "zgodnosc_wg_detektora": round((c["TP"] + c["FP"]) / n, 3) if n else None,
            "identyczny_zbior_akcji": round(exact / n_set, 3) if n_set else None,
            "na_akcje": {a: {"precyzja": round(tp[a] / (tp[a] + fp[a]), 2) if tp[a] + fp[a] else None,
                             "czulosc": round(tp[a] / (tp[a] + fn[a]), 2) if tp[a] + fn[a] else None,
                             "n_prawda": tp[a] + fn[a]} for a in ACTIONS},
        }
    truth_only = [labels[r["id"]] for r in key if r["id"] in labels and labels[r["id"]]["requested_done"] != "unclear"]
    res["oceny"] = {"n": len(truth_only),
                    "tylko_zamowiona": sum(1 for r in key if r["id"] in labels and labels[r["id"]]["requested_done"] == "yes"
                                           and set(labels[r["id"]]["actions"]) == {r["req"]}),
                    "unclear": sum(1 for v in labels.values() if v["requested_done"] == "unclear")}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", type=Path, required=True)
    ap.add_argument("--labels", type=Path, nargs="+", required=True)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    key = json.loads(a.key.read_text(encoding="utf-8"))
    labels = {}
    for f in a.labels:
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                labels[int(r["id"])] = r
    res = evaluate(key, labels)
    out = json.dumps(res, indent=1, ensure_ascii=False)
    if a.json:
        a.json.write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()

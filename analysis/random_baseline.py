"""Pętla wobec losowania z katalogu G przy tym samym budżecie (dok. 20 §5; eksploracyjnie).

Dla pary (zbiór, ziarno): szansa, że najlepszy z 25 losowych potoków katalogu osiągnie cel,
1 − (1 − p̂)^25, p̂ = odsetek z 400 losowań ≥ y* (tolerancja 1e-9). Suma po parach to oczekiwana
liczba dojść losowania; porównanie z dojściami pętli dokładnym ogonem rozkładu Poissona-dwumianowego.

    python -m analysis.random_baseline --prediction results/controller_study/prediction_test.json \
        --catalog results/controller_study/catalog/zp
"""

import argparse
import json

from analysis.prediction_test import TOL, load_catalog

BUDGET = 25
EXCLUDED = {("steel-plates-fault", 13, "1")}   # zmiana zadania (dok. 19, 14.11.2026)


def poisson_binomial_tail(ps: list[float], k: int) -> float:
    dist = [1.0]
    for p in ps:
        new = [0.0] * (len(dist) + 1)
        for i, v in enumerate(dist):
            new[i] += v * (1 - p)
            new[i + 1] += v * p
        dist = new
    return float(sum(dist[k:]))


def compare(prediction: dict, catalog: dict, step: int, eta: str) -> dict:
    rows = [r for r in prediction[f"m{step}|eta={eta}"]["rows"] if (r["dataset"], r["seed"], eta) not in EXCLUDED]
    ps, reached, by = [], 0, {}
    for r in rows:
        scores = catalog[(r["dataset"], r["seed"])]
        p_hat = sum(v >= r["target"] - TOL for v in scores) / len(scores)
        p_rand = 1 - (1 - p_hat) ** BUDGET
        ps.append(p_rand)
        reached += int(r["reached"])
        d = by.setdefault(r["dataset"], {"loop": 0, "random_expected": 0.0, "pairs": 0})
        d["loop"] += int(r["reached"]); d["random_expected"] += p_rand; d["pairs"] += 1
    return {"pairs": len(rows), "loop_reached": reached, "random_expected": sum(ps),
            "p_loop_as_good_as_random": poisson_binomial_tail(ps, reached), "by_dataset": by}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prediction", required=True)
    ap.add_argument("--catalog", required=True)
    args = ap.parse_args()
    prediction = json.load(open(args.prediction, encoding="utf-8"))
    catalog = load_catalog(args.catalog)
    for step in (1, 2, 4):
        for eta in ("0", "0.1", "1"):
            c = compare(prediction, catalog, step, eta)
            print(f"c={step} eta={eta:3s} petla {c['loop_reached']}/{c['pairs']}  losowanie-{BUDGET} "
                  f"{c['random_expected']:5.1f}  P = {c['p_loop_as_good_as_random']:.2e}")


if __name__ == "__main__":
    main()

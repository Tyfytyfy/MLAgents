"""Pętla wobec losowania z katalogu G przy tym samym budżecie (dok. 20 §5; eksploracyjnie).

Dla pary (zbiór, ziarno): szansa, że najlepszy z 25 losowych potoków katalogu osiągnie cel,
1 − (1 − p̂)^25, p̂ = odsetek z 400 losowań ≥ y* (tolerancja 1e-9). Suma po parach to oczekiwana
liczba dojść losowania; porównanie z dojściami pętli dokładnym ogonem rozkładu Poissona-dwumianowego.

p̂ z 400 losowań to szacunek, nie znane p (recenzja krytyka 14.11). Trzy warianty szansy losowania:
    plug_in   — 1 − (1 − p̂)^25 (zaniża: funkcja wklęsła, a przy zerze trafień daje 0);
    jeffreys  — wartość oczekiwana 1 − (1 − p)^25 przy p ~ Beta(h + ½, n − h + ½) (główny);
    cp_upper  — 1 − (1 − p_u)^25, p_u = górna granica Cloppera-Pearsona 95% w każdej parze
                (skrajnie pesymistyczny dla pętli).

    python -m analysis.random_baseline --prediction results/controller_study/prediction_test.json \
        --catalog results/controller_study/catalog/zp
"""

import argparse
import json
from math import exp, lgamma

from scipy.stats import beta as _beta

from analysis.prediction_test import TOL, load_catalog

BUDGET = 25
EXCLUDED = {("steel-plates-fault", 13, "1")}   # zmiana zadania (dok. 19, 14.11.2026)


def chance_random(hits: int, n: int, variant: str) -> float:
    if variant == "plug_in":
        return 1 - (1 - hits / n) ** BUDGET
    if variant == "jeffreys":
        a, b = hits + 0.5, n - hits + 0.5
        # E[(1-p)^B] przy p ~ Beta(a, b) = B(a, b + B) / B(a, b)
        log_ratio = lgamma(b + BUDGET) + lgamma(a + b) - lgamma(b) - lgamma(a + b + BUDGET)
        return 1 - exp(log_ratio)
    p_u = 1.0 if hits == n else float(_beta.ppf(0.95, hits + 1, n - hits))
    return 1 - (1 - p_u) ** BUDGET


def poisson_binomial_tail(ps: list[float], k: int) -> float:
    dist = [1.0]
    for p in ps:
        new = [0.0] * (len(dist) + 1)
        for i, v in enumerate(dist):
            new[i] += v * (1 - p)
            new[i + 1] += v * p
        dist = new
    return float(sum(dist[k:]))


def compare(prediction: dict, catalog: dict, step: int, eta: str, variant: str = "jeffreys") -> dict:
    rows = [r for r in prediction[f"m{step}|eta={eta}"]["rows"] if (r["dataset"], r["seed"], eta) not in EXCLUDED]
    ps, reached, by = [], 0, {}
    for r in rows:
        scores = catalog[(r["dataset"], r["seed"])]
        hits = sum(v >= r["target"] - TOL for v in scores)
        p_rand = chance_random(hits, len(scores), variant)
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
    for variant in ("jeffreys", "plug_in", "cp_upper"):
        print(f"--- wariant {variant}")
        for step in (1, 2, 4):
            for eta in ("0", "0.1", "1"):
                c = compare(prediction, catalog, step, eta, variant)
                print(f"c={step} eta={eta:3s} petla {c['loop_reached']}/{c['pairs']}  losowanie-{BUDGET} "
                      f"{c['random_expected']:5.1f}  P = {c['p_loop_as_good_as_random']:.1e}")


if __name__ == "__main__":
    main()

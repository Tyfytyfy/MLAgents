"""Rozmiar i moc testów z analyze.py na danych symulowanych o znanej odpowiedzi (bez GPU).

    python -m experiments.worldcist.power [--n 300] [--levels 5]
"""

import argparse

import numpy as np
import pandas as pd

import experiments.worldcist.analyze as A

K = 5  # liczba konfiguracji (planistów = wykonawców); protokół v3: 5


def simulate(rng, planner=None, coder=None, sd_pb=0.0, sd_cb=0.0, sd_plan=0.5, splits=2):
    """Przebieg = 1 binarny wynik; sd_pb/sd_cb: losowa interakcja model x zbiór (średni efekt zero), sd_plan: los planu."""
    planner, coder = planner if planner is not None else (0,) * K, coder if coder is not None else (0,) * K
    rows, base = [], rng.normal(0, 0.8, 6)
    pb, cb = rng.normal(0, sd_pb, (K, 6)), rng.normal(0, sd_cb, (K, 6))
    for b in range(6):
        for s in range(splits):
            for p in range(K):
                u = rng.normal(0, sd_plan)
                for c in range(K):
                    pr = 1 / (1 + np.exp(-(0.8 + base[b] + planner[p] + coder[c] + pb[p, b] + cb[c, b] + u)))
                    rows.append({"base": f"b{b}", "dataset": f"b{b}__s{s}", "planner": f"m{p}", "coder": f"m{c}",
                                 "y": float(rng.random() < pr)})
    return pd.DataFrame(rows)


def simulate_adherence(rng, follow: float, splits=2, n_values=3, prior=0.6):
    """Plany wybierają jedną z n_values wartości (wartość 0 częściej), kod słucha planu z szansą `follow`,
    inaczej idzie za własnym nawykiem (wartość 0 z szansą `prior`)."""
    cells = []
    for b in range(6):
        for s in range(splits):
            pr = np.r_[0.5, np.full(n_values - 1, 0.5 / (n_values - 1))]
            req = list(rng.choice(n_values, K, p=pr))
            for c in range(K):
                M = np.zeros((K, K))
                for i in range(K):
                    v = req[i] if rng.random() < follow else (0 if rng.random() < prior else rng.integers(1, n_values))
                    M[i] = [float(v == r) for r in req]
                cells.append({"dataset": f"b{b}__s{s}", "base": f"b{b}", "coder": f"m{c}", "field": "scaler_ok",
                              "planners": [chr(97 + i) for i in range(K)], "M": M, "req": req})
    return cells


def simulate_quality(rng, planner_range: float, sd_run=0.03, fail=0.1, splits=1):
    """H3: zbalansowana dokładność przebiegu = poziom zbioru + efekt planisty + szum przebiegu; porażka (p=fail) daje 1/K."""
    rows = []
    for b in range(6):
        level, nk = rng.uniform(0.6, 0.95), rng.integers(2, 8)
        for s in range(splits):
            for p in range(K):
                for c in range(K):
                    y = 1 / nk if rng.random() < fail else level + planner_range * (p / (K - 1) - 0.5) + rng.normal(0, sd_run)
                    rows.append({"base": f"b{b}", "dataset": f"b{b}__s{s}", "planner": f"m{p}", "coder": f"m{c}", "y": y})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    global K
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--levels", type=int, default=5)
    a = ap.parse_args()
    n, K = a.n, a.levels
    lin = lambda hi: tuple(np.linspace(hi, -hi, K))
    A.B = 1000
    for splits in (1, 2):
        for follow in (0.0, 0.1, 0.2, 0.4):
            p = [A.adherence_summary(simulate_adherence(np.random.default_rng(i), follow, splits), seed=i)["scaler_ok"] for i in range(n // 2)]
            print(f"podziały={splits} | zgodność: kod słucha planu w {follow:.0%} | odrzuceń {np.mean([x['p'] < 0.05 for x in p]):.3f} "
                  f"| śr. nadwyżka {np.mean([x['lift'] for x in p]):.3f} | śr. n {np.mean([x['n'] for x in p]):.0f}", flush=True)
    A.B = 300
    for splits in (1, 2):
        for rng_ in (0.0, 0.01, 0.02, 0.04):
            hit = np.mean([A.factor_test(simulate_quality(np.random.default_rng(i), rng_, splits=splits), "planner", "y", seed=i)["p"] < 0.05
                           for i in range(n)])
            print(f"H3 podziały={splits} | rozstęp planistów {rng_:.2f} | odrzuceń {hit:.3f}", flush=True)
    cases = [("H0 ostra", {}), ("H0, planista x zbiór sd 1", {"sd_pb": 1.0}), ("H0, wykonawca x zbiór sd 1", {"sd_cb": 1.0}),
             ("wykonawca jak w Z1 (94/76/60/60%)", {"coder": (2.0, 0.35) + (-0.4,) * (K - 2)}),
             ("planista: różnica ok. 25 pp", {"planner": lin(0.6)}),
             ("planista: różnica ok. 10 pp", {"planner": lin(0.25)})]
    for splits in (1, 2):
        for name, kw in cases:
            hit = {"planner": 0, "coder": 0}
            for i in range(n):
                df = simulate(np.random.default_rng(i), splits=splits, **kw)
                for f in hit:
                    hit[f] += A.factor_test(df, f, "y", seed=i)["p"] < 0.05
            print(f"podziały={splits} | {name:38s} | planista {hit['planner'] / n:.3f} | wykonawca {hit['coder'] / n:.3f}", flush=True)


if __name__ == "__main__":
    main()

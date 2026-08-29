"""
Co osiągnąłby model zastępczy na zbiorach, na których mierzyliśmy agenta?

Siatka z analysis/action_space_signal.py zawiera wynik KAŻDEJ z 480 specyfikacji,
więc sterownik surogatowy można przepuścić po niej bez uruchamiania agenta i bez
kosztów API. Punktem startowym są wyniki sondy portfelowej — dokładnie tak, jak
w docelowym przepływie.

Porównanie z agentem jest przybliżone: siatka liczona jest 3-krotną walidacją na
podpróbce, a agent 10-krotną na pełnych danych. Liczby nie są wprost porównywalne,
ale luka do OPTIMUM SIATKI już tak — i to ona mówi, ile z osiągalnego zdobywa każde
podejście.

Użycie:
    python -m analysis.surrogate_validation
    python -m analysis.surrogate_validation --budgets 10 15 30 --reps 100
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlagents.paths import RESULTS_DIR
from mlagents.surrogate.model import SurrogateController
from mlagents.surrogate.space import FIELDS, build_space

# siatka używa nazw skróconych; sterownik pełnych ścieżek
GRID_NAMES = {
    "scaler": {None: "brak", "sklearn.preprocessing.StandardScaler": "Standard",
               "sklearn.preprocessing.MinMaxScaler": "MinMax",
               "sklearn.preprocessing.RobustScaler": "Robust",
               "sklearn.preprocessing.PowerTransformer": "Power"},
    "selector": {None: "brak", "sklearn.feature_selection.VarianceThreshold": "Wariancja",
                 "sklearn.feature_selection.SelectKBest": "KBest50",
                 "sklearn.decomposition.PCA": "PCA"},
    "sampler": {None: "brak", "imblearn.over_sampling.SMOTE": "SMOTE",
                "imblearn.under_sampling.RandomUnderSampler": "Undersampling",
                "class_weight": "class_weight"},
    "model": {"sklearn.linear_model.LogisticRegression": "LogReg", "sklearn.svm.SVC": "SVC",
              "sklearn.neighbors.KNeighborsClassifier": "KNN",
              "sklearn.ensemble.RandomForestClassifier": "RandomForest",
              "sklearn.ensemble.ExtraTreesClassifier": "ExtraTrees",
              "sklearn.ensemble.HistGradientBoostingClassifier": "HistGB"},
}
# wynik agenta po naprawach, wariant bez sondy (results/controller_study/20260829_001705)
AGENT = {"cmc": 0.5709, "steel-plates-fault": 0.8063, "mfeat-morphological": 0.7190}


def lookup(grid: dict, spec: dict):
    return grid.get(tuple(GRID_NAMES[f][spec[f]] for f in FIELDS))


def portfolio_from_grid(grid: dict, space: dict) -> list[dict]:
    """Sonda: 6 modeli ze StandardScaler, bez selekcji i przepróbkowania."""
    out = []
    for path, short in GRID_NAMES["model"].items():
        v = grid.get(("Standard", "brak", "brak", short))
        if v is not None:
            out.append({"model": path.rsplit(".", 1)[-1], "scaler": "StandardScaler",
                        "accuracy": float(v), "std": 0.0})
    return out


def run(grid: dict, space: dict, budget: int, seed: int, with_probe: bool) -> float:
    ctrl = SurrogateController(space, seed=seed)
    used = 0
    if with_probe:
        used = ctrl.seed_from_portfolio(portfolio_from_grid(grid, space))
    for _ in range(max(0, budget - used)):
        spec, _ = ctrl.select()
        ctrl.observe(spec, lookup(grid, spec))
    scores = [v for _, v in ctrl.observations]
    return max(scores) if scores else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--budgets", nargs="+", type=int, default=[10, 15, 30])
    ap.add_argument("--reps", type=int, default=60)
    args = ap.parse_args()

    df = pd.read_csv(RESULTS_DIR / "action_space_signal.csv").dropna(subset=["accuracy"])
    space = build_space()
    rows = []
    for name, g in df.groupby("dataset"):
        grid = {tuple(r[f] for f in FIELDS): r.accuracy for _, r in g.iterrows()}
        opt = g.accuracy.max()
        probe_best = max(r["accuracy"] for r in portfolio_from_grid(grid, space))
        print(f"\n=== {name}  (optimum siatki {opt:.4f}, sonda {probe_best:.4f}, "
              f"agent {AGENT.get(name, float('nan')):.4f}) ===")
        for budget in args.budgets:
            for tag, probe in (("bez sondy", False), ("z sondą", True)):
                v = [run(grid, space, budget, s, probe) for s in range(args.reps)]
                m = float(np.mean(v))
                hits = 100.0 * float(np.mean(np.asarray(v) >= opt - 1e-12))
                print(f"  budżet {budget:3}  {tag:10} {m:.4f}  "
                      f"(luka {m-opt:+.4f}, {hits:.0f}% trafień w optimum)")
                rows.append({"dataset": name, "budget": budget, "probe": probe, "hits_pct": hits,
                             "mean": m, "gap": m - opt, "optimum": opt,
                             "probe_best": probe_best, "agent": AGENT.get(name)})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "surrogate_validation.csv", index=False)
    print(f"\nZapisano: {RESULTS_DIR / 'surrogate_validation.csv'}")


if __name__ == "__main__":
    main()

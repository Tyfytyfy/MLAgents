"""
Punkty odniesienia dla zbiorów CC18 — w protokole dopasowanym do porównania.

Bez dopasowania protokołu porównanie „sufit siatki 0,8006 vs AutoGluon 0,7960" jest
bez wartości: siatka liczy 3-krotną walidację na podpróbce ≤2000 wierszy, a agent po
przebudowie liczy 10-krotną na pełnych danych. Ten skrypt pozwala policzyć jedno i drugie.

Tryby:
  --folds 3  --max-rows 2000   protokół SIATKI (porównanie z action_space_signal)
  --folds 10 --max-rows 0      protokół AGENTA (porównanie z pętlą poprawy)

Porównywane:
  AutoGluon   — stos modeli z baggingiem, limit czasu na fold
  FLAML       — przeszukiwanie z budżetem czasowym
  TabPFN      — model wstępnie wytrenowany, bez przeszukiwania
  RF default  — najprostsze sensowne odniesienie

Użycie:
    python -m analysis.baselines_cc18
    python -m analysis.baselines_cc18 --folds 10 --max-rows 0 --time-budget 60
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.action_space_signal import ZBIORY_DOMYSLNE, N_SPLITS, MAX_ROWS, wczytaj
from mlagents.paths import RESULTS_DIR

warnings.filterwarnings("ignore")


def autogluon(X_train, y_train, X_test, budget):
    from autogluon.tabular import TabularPredictor
    import tempfile
    train = X_train.copy()
    train["__label"] = y_train.values
    with tempfile.TemporaryDirectory() as tmp:
        predictor = TabularPredictor(label="__label", path=tmp, verbosity=0)
        predictor.fit(train, time_limit=budget, presets="medium_quality")
        return predictor.predict(X_test).to_numpy()


def flaml(X_train, y_train, X_test, budget):
    from flaml import AutoML
    automl = AutoML()
    automl.fit(X_train, y_train, task="classification", time_budget=budget, verbose=0)
    return automl.predict(X_test)


def tabpfn(X_train, y_train, X_test, budget):
    from tabpfn import TabPFNClassifier
    model = TabPFNClassifier()
    model.fit(X_train.to_numpy(), y_train.to_numpy())
    return model.predict(X_test.to_numpy())


def rf_default(X_train, y_train, X_test, budget):
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1)
    model.fit(X_train, y_train)
    return model.predict(X_test)


METHODS = {"AutoGluon": autogluon, "FLAML": flaml, "TabPFN": tabpfn, "RF default": rf_default}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=ZBIORY_DOMYSLNE)
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--time-budget", type=int, default=60, help="sekundy na fold")
    parser.add_argument("--folds", type=int, default=N_SPLITS)
    parser.add_argument("--max-rows", type=int, default=MAX_ROWS,
                        help="0 = pełne dane (protokół agenta)")
    parser.add_argument("--tag", default=None, help="przyrostek pliku wynikowego")
    args = parser.parse_args()

    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import accuracy_score

    ceiling = None
    grid_path = RESULTS_DIR / "action_space_signal.csv"
    if grid_path.exists():
        ceiling = pd.read_csv(grid_path).dropna(subset=["accuracy"]).groupby("dataset").accuracy.max()

    rows = []
    for name in args.datasets:
        X, y = wczytaj(name, args.max_rows or 10 ** 9)
        cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=0)
        splits = list(cv.split(X, y))
        print(f"\n=== {name} — {X.shape[0]} wierszy, {X.shape[1]} cech, "
              f"{y.nunique()} klas, {args.folds} foldów ===", flush=True)

        for method in args.methods:
            fn = METHODS.get(method)
            if fn is None:
                continue
            started, scores = time.time(), []
            try:
                for train_idx, test_idx in splits:
                    pred = fn(X.iloc[train_idx], y.iloc[train_idx],
                              X.iloc[test_idx], args.time_budget)
                    scores.append(accuracy_score(y.iloc[test_idx], pred))
                mean, std = float(np.mean(scores)), float(np.std(scores))
                print(f"  {method:14} {mean:.4f} ± {std:.4f}   "
                      f"({time.time()-started:.0f}s)", flush=True)
            except Exception as exc:
                mean, std = np.nan, np.nan
                print(f"  {method:14} BŁĄD: {type(exc).__name__}: {str(exc)[:90]}", flush=True)
            rows.append({"dataset": name, "method": method, "accuracy": mean,
                         "std": std, "seconds": round(time.time() - started, 1),
                         "folds": args.folds, "max_rows": args.max_rows})

        if ceiling is not None and name in ceiling.index and args.max_rows == MAX_ROWS:
            print(f"  {'siatka 480':14} {ceiling[name]:.4f}          (sufit przestrzeni)")
            rows.append({"dataset": name, "method": "grid 480 (ceiling)",
                         "accuracy": float(ceiling[name]), "std": np.nan, "seconds": 0,
                         "folds": args.folds, "max_rows": args.max_rows})

    df = pd.DataFrame(rows)
    suffix = f"_{args.tag}" if args.tag else f"_{args.folds}fold"
    out = RESULTS_DIR / f"baselines_cc18{suffix}.csv"
    df.to_csv(out, index=False)

    print("\n" + "=" * 66)
    print(f"PUNKTY ODNIESIENIA — {args.folds} foldów, "
          f"{'pełne dane' if not args.max_rows else f'≤{args.max_rows} wierszy'}, "
          f"{args.time_budget}s/fold")
    print("=" * 66)
    print(df.pivot_table(index="method", columns="dataset", values="accuracy")
            .to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"\nZapisano: {out}")


if __name__ == "__main__":
    main()

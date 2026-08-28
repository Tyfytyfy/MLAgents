"""
Czy przewaga agenta nad siatką bierze się ze STROJENIA, czy z doboru komponentów?

Siatka (analysis/action_space_signal.py) używa modeli na domyślnych ustawieniach,
a agent stroi hiperparametry Optuną. Test: bierzemy najlepsze specyfikacje z siatki,
dokładamy do nich strojenie i sprawdzamy, czy luka do agenta się zamyka.

  luka się zamyka  -> przewaga to strojenie; dobór komponentów może robić przeszukiwanie
  luka zostaje     -> LLM trafia w coś, czego w siatce nie ma; jego rola na starcie jest realna

Protokół identyczny jak w siatce (3-fold na tej samej podpróbce), więc wyniki są
porównywalne między sobą. Wobec wyników agenta pozostaje różnica protokołu.

Użycie:
    python -m analysis.tuning_gap
    python -m analysis.tuning_gap --top 5 --trials 15
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.action_space_signal import komponenty, wczytaj, zbuduj, N_SPLITS
from mlagents.paths import RESULTS_DIR

warnings.filterwarnings("ignore")

# wyniki agenta z badania 20260827_001859 (best_value, najlepszy seed)
AGENT = {"cmc": 0.6323, "steel-plates-fault": 0.9251, "mfeat-morphological": 0.7535}

PRZESTRZENIE = {
    "LogReg":       lambda t: {"model__C": t.suggest_float("C", 1e-3, 1e3, log=True)},
    "SVC":          lambda t: {"model__C": t.suggest_float("C", 1e-2, 1e3, log=True),
                               "model__gamma": t.suggest_float("gamma", 1e-4, 1e1, log=True)},
    "RandomForest": lambda t: {"model__n_estimators": t.suggest_int("n_estimators", 100, 500),
                               "model__max_depth": t.suggest_int("max_depth", 3, 30),
                               "model__min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10)},
    "ExtraTrees":   lambda t: {"model__n_estimators": t.suggest_int("n_estimators", 100, 500),
                               "model__max_depth": t.suggest_int("max_depth", 3, 30),
                               "model__min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10)},
    "HistGB":       lambda t: {"model__learning_rate": t.suggest_float("learning_rate", .01, .5, log=True),
                               "model__max_leaf_nodes": t.suggest_int("max_leaf_nodes", 15, 127),
                               "model__min_samples_leaf": t.suggest_int("min_samples_leaf", 5, 50)},
    "KNN":          lambda t: {"model__n_neighbors": t.suggest_int("n_neighbors", 1, 40),
                               "model__weights": t.suggest_categorical("weights", ["uniform", "distance"])},
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top", type=int, default=8, help="ile najlepszych specyfikacji stroić")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--max-rows", type=int, default=2000)
    args = ap.parse_args()

    import optuna
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    siatka = pd.read_csv(RESULTS_DIR / "action_space_signal.csv")
    kat = komponenty()
    wiersze = []

    for nazwa, g in siatka.groupby("dataset"):
        X, y = wczytaj(nazwa, args.max_rows)
        cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=0)
        naj = g.nlargest(args.top, "accuracy")
        print(f"\n=== {nazwa} — stroję {len(naj)} najlepszych specyfikacji ===", flush=True)

        for _, s in naj.iterrows():
            spec = {k: s[k] for k in ("scaler", "selector", "sampler", "model")}
            przestrzen = PRZESTRZENIE.get(spec["model"])
            if przestrzen is None:
                continue

            def cel(trial):
                pipe = zbuduj(spec, kat, X.shape[1])
                try:
                    pipe.set_params(**przestrzen(trial))
                except Exception:
                    return 0.0
                try:
                    return float(np.mean(cross_val_score(pipe, X, y, cv=cv,
                                                         scoring="accuracy", n_jobs=4)))
                except Exception:
                    return 0.0

            study = optuna.create_study(direction="maximize",
                                        sampler=optuna.samplers.TPESampler(seed=0))
            study.optimize(cel, n_trials=args.trials, show_progress_bar=False)
            wiersze.append({"dataset": nazwa, **spec,
                            "bez_strojenia": s["accuracy"], "po_strojeniu": study.best_value})
            print(f"  {spec['model']:14} {spec['scaler']:9} {spec['sampler']:14} "
                  f"{s['accuracy']:.4f} -> {study.best_value:.4f} "
                  f"({study.best_value - s['accuracy']:+.4f})", flush=True)

    df = pd.DataFrame(wiersze)
    out = RESULTS_DIR / "tuning_gap.csv"
    df.to_csv(out, index=False)

    print("\n" + "=" * 72)
    print("CZY STROJENIE ZAMYKA LUKĘ DO AGENTA")
    print("=" * 72)
    print(f"\n{'zbiór':22} {'siatka':>9} {'+strojenie':>11} {'agent':>9} {'luka po':>9}")
    for nazwa, g in df.groupby("dataset"):
        bez, po = g.bez_strojenia.max(), g.po_strojeniu.max()
        a = AGENT.get(nazwa, np.nan)
        print(f"{nazwa:22} {bez:9.4f} {po:11.4f} {a:9.4f} {po - a:+9.4f}")

    print(f"\nZysk ze strojenia: średnio {(df.po_strojeniu - df.bez_strojenia).mean():+.4f}")
    print(f"Zapisano: {out}")


if __name__ == "__main__":
    main()

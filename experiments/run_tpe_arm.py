"""Ramie odniesienia: klasyczne HPO (Optuna/TPE) nad ta sama przestrzenia co nasz sterownik.

To jest jeden z dwoch punktow odniesienia z plan_porownania.md rozdz. 1. Bezposrednio testuje
teze: czy sterownik z wykonawca LLM bije klasyczne przeszukiwanie TEJ SAMEJ przestrzeni.
Yandex (arXiv 2609.16309) podal dla tego liczbe: naiwna petla LLM -0,1% wobec klasycznego HPO.

Trzy decyzje, ktore czynia porownanie uczciwym - i dwie z nich sa na NASZA niekorzysc:

1. TPE stroi TAKZE hiperparametry, nie tylko wybor komponentow. Nasz system ma akcje
   HYPERPARAMETERS, wiec odniesienie bez strojenia byloby okaleczone, a przewaga pozorna.
2. Ten sam protokol oceny co u nas: zbior testowy 20% odlozony i dotkniety RAZ, wybor przez
   4-fold po pozostalych 80% (mlagents/codegen/evaluation_template.py, PROTOCOL_622).
   To samo ziarno podzialu, wiec zbior testowy jest identyczny.
3. Budzet zrownany w DOPASOWANIACH MODELU, nie w iteracjach: nasz przebieg to
   n_iteracji x n_foldow + sonda portfelowa, wiec liczba prob TPE wynika z tego rachunku,
   a nie z wygody.

Metryka wyboru i raportu jest ta sama co u nas (accuracy; F1 dostepne w zapisie).

Uzycie:
  python -m experiments.run_tpe_arm --datasets vehicle --seeds 0 1 2 --fits 106
  python -m experiments.run_tpe_arm --datasets vehicle --iterations 25 --folds 4 --portfolio 6
"""

import argparse
import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from mlagents.codegen.evaluation_template import N_SPLITS_INNER, TEST_FRACTION
from mlagents.paths import RESULTS_DIR, SUITE_CC18, SUITE_CTR23, SUITE_MGR26
from mlagents.surrogate.space import CORE_SPACE, supports_class_weight

warnings.filterwarnings("ignore")
SUITES = {"cc18": SUITE_CC18, "ctr23": SUITE_CTR23, "mgr_26": SUITE_MGR26}
OUT_DIR = RESULTS_DIR / "tpe_arm"


# --- przestrzen hiperparametrow per model -------------------------------------------------
# Zakresy umyslnie szerokie: odniesienie ma byc mocne, nie grzeczne. Wartosci odpowiadaja
# temu, o co nasz generator prosi w akcji HYPERPARAMETERS (patrz strategy_contract.HINTS).
def suggest_model(trial, path: str):
    import importlib
    module, _, cls = path.rpartition(".")
    obj = getattr(importlib.import_module(module), cls)
    kw = {}
    if cls == "LogisticRegression":
        kw = {"C": trial.suggest_float("C", 1e-3, 1e3, log=True),
              "max_iter": 2000}
    elif cls == "SVC":
        kw = {"C": trial.suggest_float("svc_C", 1e-2, 1e3, log=True),
              "gamma": trial.suggest_categorical("svc_gamma", ["scale", "auto"]),
              "kernel": trial.suggest_categorical("svc_kernel", ["rbf", "poly", "linear"]),
              "probability": True}
    elif cls == "KNeighborsClassifier":
        kw = {"n_neighbors": trial.suggest_int("k", 1, 50, log=True),
              "weights": trial.suggest_categorical("knn_w", ["uniform", "distance"])}
    elif cls in ("RandomForestClassifier", "ExtraTreesClassifier"):
        kw = {"n_estimators": trial.suggest_int("n_est", 100, 800, step=100),
              "max_depth": trial.suggest_categorical("depth", [None, 6, 12, 24]),
              "min_samples_leaf": trial.suggest_int("leaf", 1, 16, log=True)}
    elif cls == "HistGradientBoostingClassifier":
        kw = {"learning_rate": trial.suggest_float("lr", 0.01, 0.5, log=True),
              "max_iter": trial.suggest_int("hgb_iter", 100, 600, step=100),
              "max_leaf_nodes": trial.suggest_int("leaves", 15, 127, log=True),
              "l2_regularization": trial.suggest_float("l2", 1e-8, 1.0, log=True)}
    if "random_state" in obj.__init__.__code__.co_varnames:
        kw["random_state"] = 0
    return obj(**kw)


def build_step(path: str | None, trial, tag: str):
    if path is None:
        return None
    import importlib
    module, _, cls = path.rpartition(".")
    obj = getattr(importlib.import_module(module), cls)
    kw = {}
    if cls == "SelectKBest":
        kw = {"k": trial.suggest_int("kbest", 2, 64, log=True)}
    elif cls == "PCA":
        kw = {"n_components": trial.suggest_float("pca", 0.5, 0.99)}
    elif cls == "VarianceThreshold":
        kw = {"threshold": trial.suggest_float("vt", 0.0, 0.2)}
    elif cls == "SMOTE":
        kw = {"k_neighbors": trial.suggest_int("smote_k", 1, 10), "random_state": 0}
    elif cls == "RandomUnderSampler":
        kw = {"random_state": 0}
    try:
        return obj(**kw)
    except Exception:
        return obj()


def make_pipeline(trial, X, y):
    """Buduje pipeline z tej samej przestrzeni co CORE_SPACE, plus hiperparametry."""
    scaler = trial.suggest_categorical("scaler", [str(v) for v in CORE_SPACE["scaler"]])
    selector = trial.suggest_categorical("selector", [str(v) for v in CORE_SPACE["selector"]])
    sampler = trial.suggest_categorical("sampler", [str(v) for v in CORE_SPACE["sampler"]])
    model_path = trial.suggest_categorical("model", list(CORE_SPACE["model"]))
    none = lambda v: None if v == "None" else v

    est = suggest_model(trial, model_path)
    if none(sampler) == "class_weight":
        if supports_class_weight(model_path):
            est.set_params(class_weight="balanced")
        # gdy model nie wspiera - pomijamy, tak jak enumerate_specs pomija niewykonalne pary
    kroki = []
    s = build_step(none(scaler), trial, "scaler")
    if s is not None:
        kroki.append(("scaler", s))
    sel = build_step(none(selector), trial, "selector")
    if sel is not None:
        kroki.append(("selector", sel))
    samp = none(sampler)
    if samp and samp != "class_weight":
        obj = build_step(samp, trial, "sampler")
        if obj is not None:
            from imblearn.pipeline import Pipeline as ImbPipeline
            kroki.append(("sampler", obj)); kroki.append(("model", est))
            return ImbPipeline(kroki)
    kroki.append(("model", est))
    return Pipeline(kroki)


def cv_score(pipe, X, y, folds, seed):
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    sc = []
    for tr, te in cv.split(X, y):
        p = clone(pipe)
        p.fit(X.iloc[tr], y.iloc[tr])
        sc.append(float(accuracy_score(y.iloc[te], p.predict(X.iloc[te]))))
    return float(np.mean(sc)), sc


def ece(proba, y_true, y_pred, n_bins=10):
    conf = proba.max(axis=1)
    ok = (np.asarray(y_pred) == np.asarray(y_true)).astype(float)
    bins = np.clip((conf * n_bins).astype(int), 0, n_bins - 1)
    return float(sum(abs(ok[bins == b].mean() - conf[bins == b].mean()) * (bins == b).sum() / len(bins)
                     for b in range(n_bins) if (bins == b).sum() > 0))


def run_one(cfg, seed: int, n_trials: int, folds: int, split_seed: int) -> dict:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    df = pd.read_csv(cfg["_dataset_path"])
    target = cfg.get("target_column") or df.columns[-1]
    df = df.dropna(subset=[target])
    X, y = df.drop(columns=[target]), df[target]
    # numeryczne wejscie: TPE nie ma generatora, ktory zakodowalby kolumny tekstowe
    X = pd.get_dummies(X, dummy_na=True) if X.select_dtypes(exclude=[np.number]).shape[1] else X
    X = X.fillna(X.median(numeric_only=True))

    idx = np.arange(len(y))
    idx_sel, idx_test = train_test_split(idx, test_size=TEST_FRACTION,
                                         random_state=split_seed, stratify=y)
    X_sel, y_sel = X.iloc[idx_sel].reset_index(drop=True), y.iloc[idx_sel].reset_index(drop=True)
    X_test, y_test = X.iloc[idx_test], y.iloc[idx_test]

    t0 = time.time()
    historia, bledy = [], 0

    def objective(trial):
        nonlocal bledy
        try:
            pipe = make_pipeline(trial, X_sel, y_sel)
            v, _ = cv_score(pipe, X_sel, y_sel, folds, seed)
        except Exception:
            bledy += 1
            return 0.0
        historia.append(v)
        return v

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, catch=(Exception,))

    # najlepsza proba -> dopasowanie na calych 80% -> jedna ocena na tescie
    best = study.best_trial
    pipe = make_pipeline(optuna.trial.FixedTrial(best.params), X_sel, y_sel)
    pipe.fit(X_sel, y_sel)
    pred = pipe.predict(X_test)
    labels = sorted(set(y.tolist()))
    rec = {"dataset": cfg["_name"], "arm": "tpe", "seed": seed, "status": "success",
           "n_trials": n_trials, "folds": folds, "split_seed": split_seed,
           "model_fits": n_trials * folds + 1, "failed_trials": bledy,
           "best_value": float(best.value), "report_mean": float(best.value),
           "value_history": [round(v, 6) for v in historia],
           "test_accuracy": float(accuracy_score(y_test, pred)),
           "test_f1_weighted": float(f1_score(y_test, pred, average="weighted", zero_division=0)),
           "test_f1_binary": (float(f1_score(y_test, pred, average="binary", zero_division=0))
                              if len(labels) == 2 else None),
           "test_n": int(len(idx_test)),
           "best_params": {k: (str(v) if v is None else v) for k, v in best.params.items()},
           "seconds": round(time.time() - t0, 1)}
    try:
        pr = pipe.predict_proba(X_test)
        rec["test_roc_auc"] = float(roc_auc_score(y_test, pr[:, 1]) if pr.shape[1] == 2
                                    else roc_auc_score(y_test, pr, multi_class="ovr", average="weighted"))
        rec["test_ece"] = ece(pr, y_test, pred)
    except Exception:
        rec["test_roc_auc"] = rec["test_ece"] = None
    rec["selection_minus_test"] = round(rec["report_mean"] - rec["test_accuracy"], 6)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="cc18", choices=sorted(SUITES))
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--folds", type=int, default=N_SPLITS_INNER)
    ap.add_argument("--split-seed", type=int, default=42)
    # Zrownanie budzetu: albo podaj liczbe dopasowan wprost, albo opisz nasz przebieg.
    ap.add_argument("--fits", type=int, default=None,
                    help="budzet w dopasowaniach modelu; nadpisuje --iterations/--portfolio")
    ap.add_argument("--iterations", type=int, default=25, help="iteracje naszej petli")
    ap.add_argument("--portfolio", type=int, default=6, help="dopasowania sondy portfelowej")
    ap.add_argument("--tag", default="tpe")
    args = ap.parse_args()

    budzet = args.fits if args.fits else args.iterations * args.folds + args.portfolio
    n_trials = max(1, budzet // args.folds)
    print(f"Budzet {budzet} dopasowan modelu -> {n_trials} prob TPE po {args.folds} foldow "
          f"({n_trials * args.folds} dopasowan w probach + 1 koncowe)")

    suite_dir = SUITES[args.suite]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"runs_{args.tag}_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
    for name in args.datasets:
        cfg = yaml.safe_load((suite_dir / name / "config.yaml").read_text(encoding="utf-8"))
        cfg["_name"] = name
        cfg["_dataset_path"] = suite_dir / name / cfg["dataset_path"]
        for seed in args.seeds:
            r = run_one(cfg, seed, n_trials, args.folds, args.split_seed)
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"  {name:<24} seed {seed}: wybor {r['report_mean']:.4f}  "
                  f"test {r['test_accuracy']:.4f}  ECE {r['test_ece'] if r['test_ece'] is None else round(r['test_ece'],4)}  "
                  f"obc. selekcji {r['selection_minus_test']:+.4f}  bledow {r['failed_trials']}  "
                  f"{r['seconds']}s", flush=True)
    print(f"\nzapisane: {out}")


if __name__ == "__main__":
    main()

"""Akcja G (dok. 14, lemat o operatorze globalnym): losowy potok ze stałego katalogu.

G nie korzysta z modelu językowego: losuje konfigurację, składa potok i ocenia go tak jak pętla
(podział selekcja/test jak w szablonie oceny, 4 foldy na wierszach selekcji). Rozkład losowania
nie zależy od historii, więc szansa trafienia celu p_G jest taka sama w każdym stanie.

Skrypt szacuje na CPU:
    sufit   najlepszy wynik selekcji osiągalny w katalogu (dolne oszacowanie z n losowań)
    p_G     odsetek losowań z wynikiem >= y*, z dolną granicą Cloppera-Pearsona

    python -m analysis.catalog_search --dataset steel-plates-fault --seed 14 --n 400 \
        --target 0.799948 --out results/controller_study/catalog/steel_s14.csv
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.svm import SVC

from experiments.run_controller_study import SUITES, load_config
from mlagents.codegen.evaluation_template import N_SPLITS_INNER, RANDOM_SEED, TEST_FRACTION
from mlagents.probe.portfolio import _prepare

FAMILIES = ["hist_gb", "random_forest", "extra_trees", "logistic", "svc", "knn", "lightgbm", "xgboost"]
SCALERS = ["none", "standard", "quantile"]
FIELDS = ["draw", "family", "scaler", "params", "score", "seconds", "status"]


def _loguniform(rng, low, high):
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def sample_config(rng: np.random.Generator) -> dict:
    """Jedno losowanie z katalogu: rodzina jednostajnie, potem jej hiperparametry."""
    family = FAMILIES[rng.integers(len(FAMILIES))]
    scaler = SCALERS[rng.integers(len(SCALERS))]
    balanced = bool(rng.integers(2))
    if family == "hist_gb":
        p = {"learning_rate": _loguniform(rng, 0.01, 0.3), "max_iter": int(rng.integers(100, 501)),
             "max_leaf_nodes": int(rng.integers(15, 64)), "min_samples_leaf": int(rng.integers(5, 51)),
             "l2_regularization": float(rng.uniform(0, 1))}
    elif family in ("random_forest", "extra_trees"):
        p = {"n_estimators": int(rng.integers(200, 601)),
             "max_features": ["sqrt", "log2", float(rng.uniform(0.3, 0.8))][rng.integers(3)],
             "min_samples_leaf": int(rng.integers(1, 6))}
    elif family == "logistic":
        p = {"C": _loguniform(rng, 1e-3, 1e2)}
    elif family == "svc":
        p = {"C": _loguniform(rng, 0.1, 100), "gamma": _loguniform(rng, 1e-4, 1.0)}
    elif family == "knn":
        p = {"n_neighbors": int(rng.integers(1, 31)), "weights": ["uniform", "distance"][rng.integers(2)]}
    elif family == "lightgbm":
        p = {"learning_rate": _loguniform(rng, 0.01, 0.3), "n_estimators": int(rng.integers(100, 601)),
             "num_leaves": int(rng.integers(15, 128)), "subsample": float(rng.uniform(0.6, 1.0)),
             "subsample_freq": 1,   # bez tego LightGBM ignoruje subsample
             "colsample_bytree": float(rng.uniform(0.5, 1.0)), "reg_lambda": _loguniform(rng, 1e-3, 10)}
    else:
        p = {"learning_rate": _loguniform(rng, 0.01, 0.3), "n_estimators": int(rng.integers(100, 601)),
             "max_depth": int(rng.integers(3, 11)), "subsample": float(rng.uniform(0.6, 1.0)),
             "colsample_bytree": float(rng.uniform(0.5, 1.0)), "reg_lambda": _loguniform(rng, 1e-3, 10)}
    if family not in ("knn", "lightgbm", "xgboost") and balanced:
        p["class_weight"] = "balanced"
    return {"family": family, "scaler": scaler, "params": p}


def build_pipeline(config: dict, threads: int = 2) -> Pipeline:
    family, p = config["family"], dict(config["params"])
    if family == "hist_gb":
        model = HistGradientBoostingClassifier(random_state=RANDOM_SEED, **p)
    elif family == "random_forest":
        model = RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=threads, **p)
    elif family == "extra_trees":
        model = ExtraTreesClassifier(random_state=RANDOM_SEED, n_jobs=threads, **p)
    elif family == "logistic":
        model = LogisticRegression(max_iter=3000, **p)
    elif family == "svc":
        model = SVC(**p)
    elif family == "knn":
        model = KNeighborsClassifier(**p)
    elif family == "lightgbm":
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(random_state=RANDOM_SEED, n_jobs=threads, verbose=-1,
                               deterministic=True, force_row_wise=True, **p)
    else:
        from xgboost import XGBClassifier
        model = XGBClassifier(random_state=RANDOM_SEED, n_jobs=threads, **p)
    steps = []
    if config["scaler"] == "standard":
        steps.append(("scaler", StandardScaler()))
    elif config["scaler"] == "quantile":
        steps.append(("scaler", QuantileTransformer(n_quantiles=200, random_state=RANDOM_SEED)))
    return Pipeline(steps + [("classifier", model)])


def selection_folds(csv_path, target, split_seed: int):
    """Wiersze selekcji i foldy dokładnie jak w szablonie oceny pętli."""
    X, y = _prepare(str(csv_path), target)
    selection, _ = train_test_split(np.arange(len(y)), test_size=TEST_FRACTION,
                                    random_state=split_seed, stratify=np.asarray(y))
    X_sel, y_sel = X.iloc[selection].reset_index(drop=True), y.iloc[selection].reset_index(drop=True)
    y_codes = np.unique(np.asarray(y_sel), return_inverse=True)[1]   # xgboost wymaga 0..k-1
    folds = list(StratifiedKFold(N_SPLITS_INNER, shuffle=True, random_state=RANDOM_SEED)
                 .split(X_sel, y_codes))
    return X_sel, y_codes, folds


class DrawTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise DrawTimeout()


def cv_score(pipe: Pipeline, X, y, folds) -> float:
    scores = []
    for tr, te in folds:
        fitted = clone(pipe).fit(X.iloc[tr], y[tr])
        scores.append(accuracy_score(y[te], fitted.predict(X.iloc[te])))
    return float(np.mean(scores))


def summarize(scores: list[float], target: float | None, alpha: float = 0.05) -> dict:
    from scipy.stats import beta
    out = {"n": len(scores), "ceiling": max(scores) if scores else None}
    if target is not None and scores:
        k = sum(s >= target for s in scores)
        out.update(target=target, hits=k, p_G=k / len(scores),
                   p_G_lb=0.0 if k == 0 else float(beta.ppf(alpha, k, len(scores) - k + 1)),
                   p_G_ub=float(beta.ppf(1 - alpha, k + 1, len(scores) - k)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="cc18", choices=sorted(SUITES))
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True, help="ziarno podziału selekcja/test")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--target", type=float)
    ap.add_argument("--catalog-seed", type=int, default=20261112)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=600,
                    help="limit sekund na losowanie; przekroczenie liczy się jako wynik 0 (porażka G)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import signal
    signal.signal(signal.SIGALRM, _alarm)

    cfg = load_config(SUITES[args.suite], args.dataset)
    X, y, folds = selection_folds(cfg["_dataset_path"], cfg.get("target_column"), args.seed)
    rng = np.random.default_rng(args.catalog_seed)
    configs = [sample_config(rng) for _ in range(args.n)]   # te same losowania przy wznowieniu
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(out.open(encoding="utf-8"))) if out.exists() else []
    with out.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        if not rows:
            writer.writeheader()
        for i in range(len(rows), args.n):
            c, started = configs[i], time.time()
            status = "ok"
            try:
                signal.alarm(args.timeout)
                score = cv_score(build_pipeline(c, args.threads), X, y, folds)
            except DrawTimeout:      # za wolne losowanie: porażka G, jak awaria
                print(i, c["family"], "limit czasu", flush=True)
                score, status = 0.0, "timeout"
            except Exception as e:   # losowanie, które się nie uczy, liczy się jako porażka G
                print(i, c["family"], "blad:", e, flush=True)
                score, status = 0.0, "error"
            finally:
                signal.alarm(0)
            row = {"draw": i, "family": c["family"], "scaler": c["scaler"],
                   "params": json.dumps(c["params"]), "score": score,
                   "seconds": round(time.time() - started, 1), "status": status}
            writer.writerow(row)
            f.flush()
            rows.append(row)
    scores = [float(r["score"]) for r in rows]
    result = summarize(scores, args.target)
    best = max(rows, key=lambda r: float(r["score"]))
    result["best"] = {k: best[k] for k in ("draw", "family", "scaler", "params", "score")}
    print(json.dumps(result, indent=1))
    out.with_suffix(".json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

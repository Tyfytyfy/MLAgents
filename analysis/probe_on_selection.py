"""Punkt odniesienia b(d, s) z planu analizy (dok. 19 §2).

Zapisany w Z4 `portfolio_best` liczono na całym zbiorze, z wierszami testowymi. Tu ta sama sonda
(6 potoków, StandardScaler) liczona jest od nowa na wierszach selekcji danego ziarna, 4 foldami
jak w pętli. Najlepszy potok dostaje jeden wynik testowy: dopasowanie na 80%, ocena na 20%.

    python -m analysis.probe_on_selection --datasets vehicle churn --seeds 10 11 --out probe.csv
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from experiments.run_controller_study import SUITES, load_config
from mlagents.codegen.evaluation_template import N_SPLITS_INNER, RANDOM_SEED, TEST_FRACTION
from mlagents.probe.portfolio import _prepare, default_models, default_scalers

FIELDS = ["dataset", "split_seed", "best_model", "selection_score", "test_score", "n_selection",
          "n_test", "seconds"]


def probe_one(csv_path, target, split_seed: int) -> dict:
    started = time.time()
    # Kodowanie i imputacja bez etykiet, jak w sondzie. Podział jak w szablonie oceny.
    X, y = _prepare(str(csv_path), target)
    selection, test = train_test_split(np.arange(len(y)), test_size=TEST_FRACTION,
                                       random_state=split_seed, stratify=np.asarray(y))
    X_sel, y_sel = X.iloc[selection], y.iloc[selection]
    folds = list(StratifiedKFold(N_SPLITS_INNER, shuffle=True, random_state=RANDOM_SEED)
                 .split(X_sel, y_sel))
    scaler = default_scalers(False)["StandardScaler"]
    scores = {}
    for name, estimator in default_models().items():
        pipe = Pipeline([("scaler", clone(scaler)), ("classifier", clone(estimator))])
        fold_scores = []
        for tr, te in folds:
            fitted = clone(pipe).fit(X_sel.iloc[tr], y_sel.iloc[tr])
            fold_scores.append(accuracy_score(y_sel.iloc[te], fitted.predict(X_sel.iloc[te])))
        scores[name] = (float(np.mean(fold_scores)), pipe)
    best = max(scores, key=lambda name: scores[name][0])
    final = clone(scores[best][1]).fit(X_sel, y_sel)
    return {"best_model": best, "selection_score": scores[best][0],
            "test_score": float(accuracy_score(y.iloc[test], final.predict(X.iloc[test]))),
            "n_selection": len(selection), "n_test": len(test),
            "seconds": round(time.time() - started, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="cc18", choices=sorted(SUITES))
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    done = set()
    if out.exists():
        with out.open(encoding="utf-8") as f:
            done = {(r["dataset"], int(r["split_seed"])) for r in csv.DictReader(f)}
    with out.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        if not done:
            writer.writeheader()
        for name in args.datasets:
            cfg = load_config(SUITES[args.suite], name)
            for seed in args.seeds:
                if (cfg["dataset_name"], seed) in done:
                    continue
                row = probe_one(cfg["_dataset_path"], cfg.get("target_column"), seed)
                writer.writerow({"dataset": cfg["dataset_name"], "split_seed": seed, **row})
                f.flush()
                print(cfg["dataset_name"], seed, row, flush=True)


if __name__ == "__main__":
    main()

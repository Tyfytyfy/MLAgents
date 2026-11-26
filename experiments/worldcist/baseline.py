"""Punkty odniesienia bez LLM na tych samych podziałach: sonda portfelowa i domyślny XGBoost.

Sonda: 6 modeli portfela, wybór po 10-krotnej walidacji na train (jak w systemie), ocena na holdoucie.

    python -m experiments.worldcist.baseline --suite S --holdout H --out O/baseline.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from mlagents.probe.portfolio import default_models


def encode(train: pd.DataFrame, hold: pd.DataFrame):
    cat = [c for c in train.columns if not pd.api.types.is_numeric_dtype(train[c])]
    a, b = train.copy(), hold.copy()
    if cat:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)
        a[cat], b[cat] = enc.fit_transform(a[cat].astype(object)), enc.transform(b[cat].astype(object))
    return a.astype(float), b.astype(float)


def score(y, p):
    return {"accuracy": accuracy_score(y, p), "balanced_accuracy": balanced_accuracy_score(y, p),
            "macro_f1": f1_score(y, p, average="macro")}


def main() -> None:
    ap = argparse.ArgumentParser()
    for a in ("--suite", "--holdout", "--out"):
        ap.add_argument(a, type=Path, required=True)
    args = ap.parse_args()
    out = {}
    for cfgp in sorted(args.suite.glob("*/config.yaml")):
        cfg = yaml.safe_load(cfgp.read_text(encoding="utf-8"))
        name, t = cfg["dataset_name"], cfg["target_column"]
        tr, ho = pd.read_csv(cfgp.parent / cfg["dataset_path"]), pd.read_csv(args.holdout / f"{name}.csv")
        Xa, Xb = encode(tr.drop(columns=[t]), ho.drop(columns=[t]))
        classes = sorted(tr[t].unique())
        ya = np.array([classes.index(v) for v in tr[t]])
        yb = np.array([classes.index(v) for v in ho[t]])
        cv, res = StratifiedKFold(10, shuffle=True, random_state=42), {}
        for mname, est in default_models().items():
            pipe = Pipeline([("imp", SimpleImputer()), ("sc", StandardScaler()), ("clf", est)])
            res[mname] = (cross_val_score(pipe, Xa, ya, cv=cv, scoring="accuracy").mean(), pipe)
        best = max(res, key=lambda k: res[k][0])
        from xgboost import XGBClassifier
        xgb = XGBClassifier(random_state=42, n_jobs=2).fit(Xa, ya)
        out[name] = {"probe": best, "probe_cv": res[best][0],
                     "probe_holdout": score(yb, res[best][1].fit(Xa, ya).predict(Xb)),
                     "xgb_holdout": score(yb, xgb.predict(Xb)),
                     "majority": float(np.mean(yb == np.bincount(ya).argmax())), "n_holdout": len(yb)}
        print(name, best, round(res[best][0], 4), {k: round(v, 3) for k, v in out[name]["probe_holdout"].items()}, flush=True)
    args.out.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()

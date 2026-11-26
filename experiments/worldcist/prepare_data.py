"""Zestaw WorldCIST: 80% danych dla agentów, 20% holdoutu POZA katalogiem, który widzi runner.

Podział grupowany po wektorze cech (duplikaty nie trafiają na obie strony) i stratyfikowany.
Cel przekodowany na tekst c0, c1, ..., żeby szablon i XGBoost traktowały każdy zbiór tak samo.
Z opisu celu znika próg liczbowy; metryka główna zostaje.

    python -m experiments.worldcist.prepare_data --out data/suites/worldcist --holdout /poza/holdout
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold

from mlagents.paths import SUITE_CC18

DATASETS = ["cylinder-bands", "credit-approval", "eucalyptus", "qsar-biodeg", "mfeat-zernike", "splice"]
SPLITS = [0, 1]
OBJECTIVE = ("I want to classify this dataset using stratified 10-fold cross-validation. "
             "The primary metric is accuracy (maximize). Include recall, precision, f1, and auc-roc metrics.")


def split(df: pd.DataFrame, target: str, seed: int):
    X = df.drop(columns=[target])
    groups = pd.util.hash_pandas_object(X.astype(str), index=False).values
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    train, hold = list(cv.split(X, df[target], groups))[seed]   # s0, s1 to różne foldy: holdouty rozłączne
    assert not set(groups[train]) & set(groups[hold])
    return np.sort(train), np.sort(hold)


def prepare(dataset: str, seed: int, out: Path, holdout: Path) -> dict:
    cfg = yaml.safe_load((SUITE_CC18 / dataset / "config.yaml").read_text(encoding="utf-8"))
    df = pd.read_csv(SUITE_CC18 / dataset / cfg["dataset_path"])
    target = cfg["target_column"]
    classes = sorted(df[target].astype(str).unique())
    df[target] = df[target].astype(str).map({c: f"c{i}" for i, c in enumerate(classes)})
    train, hold = split(df, target, seed)
    name = f"{dataset}__s{seed}"
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    holdout.mkdir(parents=True, exist_ok=True)
    df.iloc[train].to_csv(d / f"{name}.csv", index=False)
    df.iloc[hold].to_csv(holdout / f"{name}.csv", index=False)
    cfg.update(dataset_name=name, dataset_path=f"{name}.csv", objective=OBJECTIVE)
    cfg.pop("reference_metrics", None)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return {"name": name, "n_train": len(train), "n_holdout": len(hold), "classes": len(classes),
            "target": target, "holdout_classes": int(df.iloc[hold][target].nunique()),
            "sha_train": hashlib.sha256((d / f"{name}.csv").read_bytes()).hexdigest()[:16],
            "sha_holdout": hashlib.sha256((holdout / f"{name}.csv").read_bytes()).hexdigest()[:16]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--holdout", type=Path, required=True)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--splits", nargs="+", type=int, default=SPLITS)
    args = ap.parse_args()
    if args.out.resolve() in [args.holdout.resolve(), *args.holdout.resolve().parents]:
        ap.error("holdout nie moze lezec w katalogu danych agentow")
    rows = [prepare(d, s, args.out, args.holdout) for d in args.datasets for s in args.splits]
    (args.out / "manifest.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()

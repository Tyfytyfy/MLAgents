"""Where is there anything to gain? Screening of CC-18 datasets before spending LLM calls.

Three runs on cmc/steel/mfeat ended within noise of the probe: on those datasets the gap
between "best stock model" and "best known model" is ~0.00-0.03. This script measures,
locally and without any LLM, for every dataset small enough to run on CPU:

  probe      best of the 6 stock models (StandardScaler + model), same folds
  tabpfn     TabPFN on the same folds (a strong reference with no search)
  gap        tabpfn - probe: what a better pipeline could still gain
  conflict   share of rows whose exact feature twin carries a different label
             (irreducible error floor, cmc: 32%)
  nl_gain    nonlinear - linear accuracy (feature_relations)

Folds: 5-fold stratified, seed 42, rows capped (stratified subsample) so the screen
finishes in about an hour. Numbers are for ranking datasets, not for reporting.

Usage: python -m analysis.screen_datasets [--max-rows 3000] [--datasets ...] [--out results/screen_cc18.csv]
"""

import argparse
import csv
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
SUITE = Path("data/suites/cc18")

PROBE = {
    "LogisticRegression": lambda: LogisticRegression(max_iter=1000, random_state=42),
    "SVC": lambda: SVC(random_state=42),
    "KNeighbors": lambda: KNeighborsClassifier(),
    "RandomForest": lambda: RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "ExtraTrees": lambda: ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "HistGB": lambda: HistGradientBoostingClassifier(random_state=42),
}


def load(name: str, max_rows: int):
    cfg = yaml.safe_load(open(SUITE / name / "config.yaml", encoding="utf-8"))
    df = pd.read_csv(SUITE / name / cfg["dataset_path"])
    target = cfg["target_column"]
    df = df.dropna(subset=[target])
    if len(df) > max_rows:
        parts = [g.sample(max(2, int(max_rows * len(g) / len(df))), random_state=0) for _, g in df.groupby(target)]
        df = pd.concat(parts)
    X = df.drop(columns=[target])
    for c in X.select_dtypes(include=["object", "category", "bool"]).columns:
        X[c] = LabelEncoder().fit_transform(X[c].astype(str))
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median(numeric_only=True)).fillna(0).reset_index(drop=True)
    y = pd.Series(LabelEncoder().fit_transform(df[target].astype(str))).reset_index(drop=True)
    return X, y, len(pd.read_csv(SUITE / name / cfg["dataset_path"]))


def cv_acc(make, X, y, folds):
    accs = []
    for tr, te in folds:
        m = make()
        m.fit(X.iloc[tr], y.iloc[tr])
        accs.append(float((np.asarray(m.predict(X.iloc[te])) == y.iloc[te].to_numpy()).mean()))
    return float(np.mean(accs))


def conflict_rate(X, y) -> float:
    key = X.astype(str).agg("|".join, axis=1)
    g = pd.DataFrame({"k": key, "y": y}).groupby("k")["y"]
    dup = [s for _, s in g if len(s) > 1]
    n = sum(len(s) for s in dup)
    wrong = sum(len(s) - s.value_counts().iloc[0] for s in dup)
    return wrong / n if n else 0.0


def screen(name: str, max_rows: int, with_tabpfn: bool) -> dict:
    t0 = time.time()
    X, y, n_full = load(name, max_rows)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
    probe = {}
    for pname, make in PROBE.items():
        try:
            probe[pname] = cv_acc(lambda: Pipeline([("s", StandardScaler()), ("m", make())]), X, y, folds)
        except Exception:
            probe[pname] = float("nan")
    best_name = max(probe, key=lambda k: (probe[k] if probe[k] == probe[k] else -1))
    row = {"dataset": name, "rows": n_full, "rows_used": len(X), "features": X.shape[1],
           "classes": int(y.nunique()), "probe_best": round(probe[best_name], 4), "probe_model": best_name,
           # wyniki WSZYSTKICH modeli sondy - prawda zmierzona do oceny doboru algorytmu
           **{f"probe_{k}": round(v, 4) for k, v in probe.items()},
           "linear": round(probe["LogisticRegression"], 4),
           "nl_gain": round(max(probe["RandomForest"], probe["HistGB"]) - probe["LogisticRegression"], 4),
           "conflict": round(conflict_rate(X, y), 3)}
    if with_tabpfn and len(X) <= 3000 and X.shape[1] <= 100 and y.nunique() <= 10:
        try:
            from tabpfn import TabPFNClassifier
            row["tabpfn"] = round(cv_acc(lambda: TabPFNClassifier(), X, y, folds), 4)
            row["gap"] = round(row["tabpfn"] - row["probe_best"], 4)
        except Exception as exc:
            row["tabpfn"] = float("nan"); row["gap"] = float("nan"); row["note"] = f"tabpfn: {type(exc).__name__}"
    else:
        row["tabpfn"] = float("nan"); row["gap"] = float("nan")
    row["seconds"] = round(time.time() - t0, 1)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rows", type=int, default=3000)
    ap.add_argument("--max-full-rows", type=int, default=20000, help="skip datasets larger than this")
    ap.add_argument("--max-features", type=int, default=300)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--no-tabpfn", action="store_true")
    ap.add_argument("--out", default="results/screen_cc18.csv")
    args = ap.parse_args()

    names = args.datasets or sorted(p.name for p in SUITE.iterdir() if (p / "config.yaml").exists())
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    fields = (["dataset", "rows", "rows_used", "features", "classes", "probe_best", "probe_model"]
              + [f"probe_{k}" for k in PROBE] +
              ["linear", "nl_gain", "conflict", "tabpfn", "gap", "seconds", "note"])
    done = set()
    if out.exists():
        done = {r["dataset"] for r in csv.DictReader(open(out, encoding="utf-8"))}
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not done:
            w.writeheader()
        for name in names:
            if name in done:
                continue
            try:
                cfg = yaml.safe_load(open(SUITE / name / "config.yaml", encoding="utf-8"))
                head = pd.read_csv(SUITE / name / cfg["dataset_path"], nrows=5)
                n_rows = sum(1 for _ in open(SUITE / name / cfg["dataset_path"], encoding="utf-8")) - 1
                if n_rows > args.max_full_rows or head.shape[1] - 1 > args.max_features:
                    print(f"{name}: pominiety ({n_rows} wierszy, {head.shape[1] - 1} cech)", flush=True)
                    continue
                row = screen(name, args.max_rows, not args.no_tabpfn)
            except Exception as exc:
                row = {"dataset": name, "note": f"{type(exc).__name__}: {str(exc)[:80]}"}
            w.writerow({k: row.get(k, "") for k in fields}); f.flush()
            print(f"{name:<38} probe {row.get('probe_best', '?')} ({row.get('probe_model', '?')})  "
                  f"tabpfn {row.get('tabpfn', '?')}  gap {row.get('gap', '?')}  conflict {row.get('conflict', '?')}  "
                  f"nl {row.get('nl_gain', '?')}  [{row.get('seconds', '?')}s]", flush=True)


if __name__ == "__main__":
    main()

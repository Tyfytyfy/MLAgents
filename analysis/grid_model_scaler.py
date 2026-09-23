"""Prawda zmierzona na siatce model x skaler — podstawa do oceny skroconej sondy.

Dzisiejsza sonda mierzy 6 modeli z jednym skalerem (StandardScaler): 6 dopasowan, wymiar
skalowania niezbadany. Propozycja: LLM wskazuje 3 modele i 2 skalery, czyli te same
6 dopasowan, ale w dwoch wymiarach. Zeby porownac te warianty, trzeba znac wynik CALEJ
siatki 6 x 5 = 30 kombinacji.

Wynik zapisujemy per zbior: accuracy kazdej kombinacji, najlepsza kombinacja, najlepszy
model przy StandardScaler (czyli to, co dostaje dzisiejsza sonda).

Uzycie: python -m analysis.grid_model_scaler [--max-rows 3000] [--out results/grid_model_scaler.jsonl]
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (MaxAbsScaler, MinMaxScaler, PowerTransformer, RobustScaler,
                                   StandardScaler)

from analysis.screen_datasets import PROBE, SUITE, load

warnings.filterwarnings("ignore")

SCALERS = {
    "StandardScaler": StandardScaler,
    "MinMaxScaler": MinMaxScaler,
    "RobustScaler": RobustScaler,
    "PowerTransformer": PowerTransformer,
    "MaxAbsScaler": MaxAbsScaler,
}


def grid(name: str, max_rows: int, folds_n: int = 5) -> dict:
    t0 = time.time()
    X, y, n_full = load(name, max_rows)
    folds = list(StratifiedKFold(folds_n, shuffle=True, random_state=42).split(X, y))
    scores = {}
    for mname, make in PROBE.items():
        for sname, smake in SCALERS.items():
            try:
                accs = []
                for tr, te in folds:
                    pipe = Pipeline([("s", smake()), ("m", make())])
                    pipe.fit(X.iloc[tr], y.iloc[tr])
                    accs.append(float((np.asarray(pipe.predict(X.iloc[te])) == y.iloc[te].to_numpy()).mean()))
                scores[f"{mname}|{sname}"] = round(float(np.mean(accs)), 4)
            except Exception:
                scores[f"{mname}|{sname}"] = None
    ok = {k: v for k, v in scores.items() if v is not None}
    best = max(ok, key=ok.get)
    std_only = {k: v for k, v in ok.items() if k.endswith("|StandardScaler")}
    best_std = max(std_only, key=std_only.get) if std_only else None
    return {"dataset": name, "rows": n_full, "rows_used": len(X), "features": X.shape[1],
            "classes": int(y.nunique()), "scores": scores,
            "best": best, "best_acc": ok[best],
            "best_standard": best_std, "best_standard_acc": std_only.get(best_std),
            "gain_scaler_dim": round(ok[best] - std_only.get(best_std, ok[best]), 4),
            "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rows", type=int, default=3000)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--out", default="results/grid_model_scaler.jsonl")
    args = ap.parse_args()

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["dataset"] for l in open(out, encoding="utf-8")} if out.exists() else set()
    names = args.datasets or sorted(p.name for p in SUITE.iterdir() if (p / "config.yaml").exists())
    for name in names:
        if name in done:
            continue
        try:
            row = grid(name, args.max_rows)
        except Exception as exc:
            print(f"{name}: BLAD {type(exc).__name__}: {str(exc)[:70]}", flush=True); continue
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{row['dataset']:<38} najlepsza {row['best']:<34} {row['best_acc']:.4f}   "
              f"sonda(StandardScaler) {row['best_standard_acc']:.4f}   "
              f"zysk z wymiaru skalera {row['gain_scaler_dim']:+.4f}  [{row['seconds']}s]", flush=True)


if __name__ == "__main__":
    main()

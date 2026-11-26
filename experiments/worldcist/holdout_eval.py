"""Ocena na holdoucie poza systemem (S2, S3).

Kod dostaje plik: wiersze treningowe, a za nimi wiersze holdoutu z etykietami-atrapami losowanymi
z klas treningowych. Model uczy się tylko na wierszach treningowych i przewiduje resztę. Prawdziwe
etykiety zna wyłącznie ten skrypt. Trzy uruchomienia: atrapy A, znów A (niedeterminizm) i B.
Naruszenie: predykcje zależą od atrap bardziej, niż tłumaczy niedeterminizm. Cechy holdoutu kod
widzi (tryb transduktywny), więc przecieku z samych X ten test nie wykrywa.

    python -m experiments.worldcist.holdout_eval --suite S --holdout H --out O
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from experiments.worldcist.cross_replay import read_rows
from mlagents.codegen.evaluation_template import _section_pattern, strip_task_guard

BODY = '''
import pandas as _pd, numpy as _np
from sklearn.base import clone as _clone
_raw = _pd.read_csv("data.csv", dtype=str, keep_default_na=False)["__T__"].values
assert len(X) == len(y) == len(_raw), "ROWS"
_yy = _np.asarray(y)
_pairs = set(zip(_raw, _yy.astype(str)))
assert len(_pairs) == len(set(_raw)) == len(set(_yy.astype(str))), "ORDER/LABELS"
# kodowanie etykiet jak w kodzie modelu (wagi klas odnoszą się do niego); tekst kodujemy jak szablon systemu
if _pd.api.types.is_numeric_dtype(_pd.Series(_yy)):
    _ylab, _back = _yy, {float(b): a for a, b in zip(_raw, _yy)}
    _dec = lambda v: _back[float(v)]
else:
    from sklearn.preprocessing import LabelEncoder as _LE
    _le = _LE().fit(_yy.astype(str)); _inv = {b: a for a, b in _pairs}
    _ylab = _le.transform(_yy.astype(str))
    _dec = lambda v: _inv[_le.classes_[int(v)]]
_X = X.reset_index(drop=True) if hasattr(X, "reset_index") else X
_tr = _X.iloc[:__N__] if hasattr(_X, "iloc") else _X[:__N__]
_te = _X.iloc[__N__:] if hasattr(_X, "iloc") else _X[__N__:]
_np.random.seed(0); __import__("random").seed(0)   # mutual_info_classif i podobne losują bez ziarna
_m = _clone(model).fit(_tr, _pd.Series(_ylab[:__N__]))
_p = _np.asarray(_m.predict(_te)).ravel()
_pd.DataFrame({"pred": [_dec(v) for v in _p]}).to_csv("holdout_pred.csv", index=False)
'''


class Failed(Exception):
    def __init__(self, category: str, detail: str = ""):
        super().__init__(detail)
        self.category, self.detail = category, detail


def run_code(code: str, df: pd.DataFrame, target: str, n: int, timeout: int):
    body = BODY.replace("__T__", target).replace("__N__", str(n))
    code = strip_task_guard(code)
    for s, b in (("PREDICTION", body), ("FEATURE_IMPORTANCE", "pass\n"), ("MODEL_TRAINING", "pass\n"),
                 ("DATA_SPLITTING", "pass\n")):
        code = _section_pattern(s).sub(lambda m: m.group(1) + b + m.group(3), code, count=1)
    if "holdout_pred.csv" not in code:
        raise Failed("no_prediction_section")
    code = re.sub(r"pd\.read_csv\s*\(\s*['\"][^'\"]*['\"]", "pd.read_csv('data.csv'", code)
    with tempfile.TemporaryDirectory() as d:
        df.to_csv(f"{d}/data.csv", index=False)
        Path(d, "run.py").write_text(code, encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if "KEY" not in k and "TOKEN" not in k}
        try:
            r = subprocess.run([sys.executable, "run.py"], cwd=d, capture_output=True, text=True, timeout=timeout, env=env)
        except subprocess.TimeoutExpired:
            raise Failed("timeout")
        last = (r.stderr.strip().splitlines() or ["?"])[-1][:200]
        if r.returncode:
            raise Failed("rows_or_order_changed" if "ROWS" in last or "ORDER/LABELS" in last else "code_error", last)
        if not Path(d, "holdout_pred.csv").exists():
            raise Failed("no_predictions", "kod skończył się przed predykcją")
        return pd.read_csv(f"{d}/holdout_pred.csv", dtype=str, keep_default_na=False)["pred"].values


def verdict(same: float, other: float) -> bool | None:
    """Kod powtarzalny: każda zależność od atrap to naruszenie. Niepowtarzalny: naruszenie dopiero przy
    różnicy dużo większej niż szum (sprawdzone przecieki dawały 0,41-0,84), mniejsza to None."""
    if same == 1.0:
        return other < 1.0
    if 1 - other > max(0.10, 3 * (1 - same)):
        return True
    return None


def evaluate(code: str, train: pd.DataFrame, hold: pd.DataFrame, target: str, timeout: int = 300) -> dict:
    labels_a = np.random.default_rng(1).choice(train[target].values, len(hold))
    # B to permutacja A: te same liczności klas, więc wagi liczone z y (class_weight, scale_pos_weight) się nie zmieniają
    labels_b = np.random.default_rng(2).permutation(labels_a)
    preds = []
    try:
        for lab in (labels_a, labels_a, labels_b):
            preds.append(run_code(code, pd.concat([train, hold.assign(**{target: lab})], ignore_index=True),
                                  target, len(train), timeout))
    except Failed as f:
        return {"holdout_ok": False, "category": f.category, "holdout_error": f.detail}
    except Exception as exc:                  # błąd oceniacza, nie modelu: do obejrzenia, nie do statystyki
        return {"holdout_ok": False, "category": "evaluator", "holdout_error": f"{type(exc).__name__}: {exc}"[:200]}
    same, other = float((preds[0] == preds[1]).mean()), float((preds[0] == preds[2]).mean())
    truth = hold[target].astype(str).values
    return {"holdout_ok": True, "category": "ok", "agree_rerun": same, "agree_other_labels": other,
            "violation": verdict(same, other), "accuracy": accuracy_score(truth, preds[0]),
            "balanced_accuracy": balanced_accuracy_score(truth, preds[0]),
            "macro_f1": f1_score(truth, preds[0], average="macro"), "n_holdout": len(hold)}


def main() -> None:
    ap = argparse.ArgumentParser()
    for a in ("--suite", "--holdout", "--out"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--source", choices=["loops", "orders"], default="loops")
    ap.add_argument("--iteration0", action="store_true", help="kod iteracji 0 zamiast najlepszego z pętli")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    field = "it0_code" if args.iteration0 else "final_code"
    path = args.out / f"holdout_{args.source}{'_it0' if args.iteration0 else ''}.jsonl"
    # timeout i błąd oceniacza liczymy od nowa przy kolejnym uruchomieniu (najlepiej z --workers 1)
    done = {tuple(r["key"]) for r in read_rows(path) if r.get("category") not in ("timeout", "evaluator")}
    todo = [r for r in read_rows(args.out / f"{args.source}.jsonl") if r.get(field) and tuple(r["key"]) not in done]

    def one(row):
        name = row["dataset"]
        cfg = yaml.safe_load((args.suite / name / "config.yaml").read_text(encoding="utf-8"))
        return {"key": row["key"], "dataset": name, **evaluate(
            row[field], pd.read_csv(args.suite / name / cfg["dataset_path"]),
            pd.read_csv(args.holdout / f"{name}.csv"), cfg["target_column"], args.timeout)}

    with ThreadPoolExecutor(args.workers) as ex, path.open("a", encoding="utf-8") as f:
        for res in ex.map(one, todo):      # ciężka praca jest w podprocesach, więc wątki wystarczą
            f.write(json.dumps(res) + "\n")
            f.flush()


if __name__ == "__main__":
    main()

"""Czy LLM wybierze LEPSZY portfel niz staly, gdy wolno mu siegnac poza szesc modeli?

Poprzedni eksperyment (analysis/algo_choice_from_profile.py) mierzyl ranking WEWNATRZ stalej
szostki i wyszlo, ze LLM jest tam mniej wiecej tak dobry jak regula "zawsze HistGB".
To jednak nie testuje wlasciwej hipotezy: wartoscia LLM-a ma byc **rozszerzanie zbioru
kandydatow**, a nie porzadkowanie gotowej listy.

Tu LLM dostaje profil zbioru i proponuje SZESC modeli z calego ekosystemu (sklearn, xgboost,
lightgbm, catboost, ...) — tyle samo dopasowan, ile kosztuje dzisiejsza sonda. Mierzymy je na
tych samych foldach i porownujemy z najlepszym ze stalej szostki.

Wynik per zbior:
  best_fixed    najlepszy ze stalej sondy (6 modeli, StandardScaler)
  best_llm      najlepszy z portfela zaproponowanego przez LLM
  delta         best_llm - best_fixed  (dodatnie = LLM wygral przy tym samym budzecie)
  outside       ile zaproponowanych modeli bylo spoza stalej szostki
  outside_won   czy zwyciezca portfela LLM-a jest spoza stalej szostki

Uzycie: python -m analysis.open_portfolio [--limit 60] [--out results/open_portfolio.jsonl]
"""

import argparse
import json
import re
import time
import warnings
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from analysis.algo_choice_from_profile import build_profile
from analysis.screen_datasets import PROBE, load
from mlagents.llm import describe, get_llm
from mlagents.surrogate.expand import resolve

load_dotenv()
warnings.filterwarnings("ignore")

N_PICK = 6          # tyle samo dopasowan co dzisiejsza sonda
FIXED = set(PROBE)

PROMPT = """You are an experienced ML practitioner choosing which models to actually measure
on a tabular dataset. You may NOT run anything: you propose, a cross-validated measurement decides.

{profile}

Propose exactly {n} classifiers worth measuring on THIS dataset. You are NOT limited to any
list - use anything importable from scikit-learn, xgboost, lightgbm or catboost. Each will be
fitted inside a pipeline with StandardScaler, on stratified 5-fold CV, scored by accuracy.

Rules:
- give the full import path, e.g. "sklearn.ensemble.HistGradientBoostingClassifier",
  "xgboost.XGBClassifier", "sklearn.discriminant_analysis.QuadraticDiscriminantAnalysis";
- classifiers only, no regressors, no clustering;
- optionally give key constructor arguments in `params` (plain JSON values only);
- pick a portfolio that covers different inductive biases rather than six variants of one idea;
- justify from the profile numbers (rows/features, class balance, skew, scales, duplicates,
  landmark scores), not from general reputation.

Return ONLY JSON:
{{"models": [{{"path": "<import path>", "params": {{}}, "why": "<short>"}}, ...],
  "reasoning": "two sentences referring to concrete numbers from the profile"}}
"""


def build(path: str, params: dict):
    import importlib
    module, _, cls = path.rpartition(".")
    obj = getattr(importlib.import_module(module), cls)
    kw = dict(params or {})
    try:
        import inspect
        sig = inspect.signature(obj.__init__).parameters
        kw = {k: v for k, v in kw.items() if k in sig}
        if "random_state" in sig and "random_state" not in kw:
            kw["random_state"] = 42
        if "verbosity" in sig:
            kw["verbosity"] = 0
        if "verbose" in sig and cls.lower().startswith(("lgbm", "catboost")):
            kw["verbose"] = -1 if cls.lower().startswith("lgbm") else 0
    except (ValueError, TypeError):
        pass
    return obj(**kw)


def cv(make, X, y, folds) -> float:
    accs = []
    for tr, te in folds:
        p = Pipeline([("s", StandardScaler()), ("m", make())])
        p.fit(X.iloc[tr], y.iloc[tr])
        accs.append(float((np.asarray(p.predict(X.iloc[te])) == y.iloc[te].to_numpy()).mean()))
    return float(np.mean(accs))


def ask(llm, profile: str) -> dict:
    raw = llm.invoke(PROMPT.format(profile=profile, n=N_PICK))
    text = raw.content if isinstance(raw.content, str) else str(raw.content)
    text = re.sub(r"```(?:json)?", "", text)
    out = json.loads(text[text.find("{"):text.rfind("}") + 1])
    u = getattr(raw, "usage_metadata", None) or {}
    out["tokens"] = (u.get("input_tokens", 0), u.get("output_tokens", 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--grid", default="results/grid_model_scaler.jsonl")
    ap.add_argument("--out", default="results/open_portfolio.jsonl")
    args = ap.parse_args()

    fixed_best = {}
    for line in open(args.grid, encoding="utf-8"):
        r = json.loads(line)
        if r.get("best_standard_acc") is not None:
            fixed_best[r["dataset"]] = (r["best_standard"].split("|")[0], r["best_standard_acc"])
    names = args.datasets or sorted(fixed_best)[:args.limit]
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["dataset"] for l in open(out, encoding="utf-8")} if out.exists() else set()
    print(f"{len(fixed_best)} zbiorow z prawda zmierzona; pytam o {len(names)} ({describe(None)})")

    llm = get_llm(None, temperature=0.0)
    rows, tok = [], [0, 0]
    for name in names:
        if name in done or name not in fixed_best:
            continue
        t0 = time.time()
        try:
            prof = build_profile(name, anon=False)
            ans = ask(llm, prof)
            X, y, _ = load(name, 3000)
            folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
        except Exception as exc:
            print(f"{name}: BLAD promptu/danych {type(exc).__name__}: {str(exc)[:80]}", flush=True); continue

        measured, failed = {}, []
        for spec in (ans.get("models") or [])[:N_PICK]:
            path = resolve(str(spec.get("path", ""))) or str(spec.get("path", ""))
            try:
                measured[path] = round(cv(lambda p=path, q=spec.get("params"): build(p, q), X, y, folds), 4)
            except Exception as exc:
                failed.append(f"{path}: {type(exc).__name__}")
        if not measured:
            print(f"{name}: zaden model nie zadzialal ({failed[:2]})", flush=True); continue

        best_llm = max(measured, key=measured.get)
        fname, facc = fixed_best[name]
        short = lambda p: p.rsplit(".", 1)[-1]
        outside = [p for p in measured if short(p) not in FIXED and short(p) not in
                   {"HistGradientBoostingClassifier", "KNeighborsClassifier"}]
        row = {"dataset": name, "best_fixed": fname, "best_fixed_acc": facc,
               "best_llm": short(best_llm), "best_llm_acc": measured[best_llm],
               "delta": round(measured[best_llm] - facc, 4),
               "proposed": [short(p) for p in measured], "measured": measured,
               "n_outside": len(outside), "outside_won": short(best_llm) in [short(p) for p in outside],
               "failed": failed, "seconds": round(time.time() - t0, 1),
               "reasoning": str(ans.get("reasoning", ""))[:300]}
        rows.append(row); tok[0] += ans["tokens"][0]; tok[1] += ans["tokens"][1]
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{name:<34} LLM {row['best_llm']:<26}{row['best_llm_acc']:.4f}  "
              f"sonda {fname:<20}{facc:.4f}  delta {row['delta']:+.4f}  "
              f"spoza listy {row['n_outside']}/{len(measured)}"
              + ("  [zwyciezca spoza listy]" if row["outside_won"] else "")
              + (f"  bledy: {len(failed)}" if failed else ""), flush=True)

    if rows:
        d = [r["delta"] for r in rows]
        print(f"\n=== {len(rows)} zbiorow")
        print(f"portfel LLM vs stala sonda: srednia {np.mean(d):+.4f}  mediana {np.median(d):+.4f}  "
              f"wygranych {sum(1 for x in d if x > 0)}/{len(d)}  remisow {sum(1 for x in d if x == 0)}")
        print(f"zwyciezca spoza stalej szostki w {sum(1 for r in rows if r['outside_won'])}/{len(rows)} zbiorach")
        print(f"srednio modeli spoza listy w portfelu: {np.mean([r['n_outside'] for r in rows]):.1f}/6, "
              f"bledow wykonania: {sum(len(r['failed']) for r in rows)}")
        print(f"tokeny: {tok[0]} in / {tok[1]} out")


if __name__ == "__main__":
    main()

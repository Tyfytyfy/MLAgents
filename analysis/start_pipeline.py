"""Czy LLM zaproponuje lepszy PUNKT STARTOWY (caly pipeline) niz sonda?

Dzisiejszy punkt startowy: najlepszy model z sondy (6 dopasowan) + StandardScaler, braki
wypelnione mediana, kolumny kategoryczne zakodowane porzadkowo. Sonda nie dotyka imputacji,
kodowania, transformacji skosnych cech, balansowania ani selekcji — a to wlasnie te decyzje
podejmuje czlowiek, patrzac na profil zbioru.

Tu LLM dostaje profil i proponuje CALY pipeline w ustalonym schemacie (imputacja, kodowanie,
skalowanie, selekcja, balansowanie, model + parametry). Budujemy go z bialej listy klas
i mierzymy na tych samych foldach.

Porownanie:
  probe_best   najlepszy model sondy + StandardScaler (koszt: 6 dopasowan)
  llm_1        pierwszy pipeline LLM-a (koszt: 1 dopasowanie)
  llm_best3    najlepszy z trzech pipeline'ow LLM-a (koszt: 3 dopasowania)

Uzycie: python -m analysis.start_pipeline [--datasets ...] [--n 3] [--out results/start_pipeline.jsonl]
"""

import argparse
import json
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder, StandardScaler

from analysis.algo_choice_from_profile import build_profile
from analysis.open_portfolio import build as build_estimator
from mlagents.llm import describe, get_llm
from mlagents.surrogate.expand import resolve

load_dotenv()
warnings.filterwarnings("ignore")
SUITE = Path("data/suites/cc18")
MAX_ROWS = 3000

PROMPT = """You are an experienced ML practitioner setting up the FIRST pipeline for a tabular
dataset. You may not run anything: you propose, a cross-validated measurement decides.

{profile}

Propose {n} complete starting pipelines, best first. Each is a JSON object:

{{"numeric_imputer": "mean|median|most_frequent|constant|knn|none",
  "categorical_encoder": "onehot|ordinal|none",
  "scaler": "<import path or null>",          e.g. "sklearn.preprocessing.PowerTransformer"
  "selector": {{"path": "<import path>", "params": {{}}}} or null,
  "sampler":  {{"path": "<imblearn path>", "params": {{}}}} or null,
  "model":    {{"path": "<import path>", "params": {{}}}},
  "why": "<one sentence tied to the profile numbers>"}}

Rules:
- anything importable from scikit-learn, xgboost, lightgbm, catboost, imblearn;
- the first pipeline is your single best bet: if only one could be measured, it is this one;
- make the {n} pipelines genuinely different (different inductive bias or different
  preprocessing), not variants of one idea;
- decide preprocessing from the profile: skew and differing scales argue for a transform,
  missing values for an imputer, class imbalance for a sampler or class_weight, many
  low-cardinality columns for one-hot;
- trees do not need scaling; distance and margin based models do.

Return ONLY JSON: {{"pipelines": [ ... ], "reasoning": "two sentences citing profile numbers"}}
"""

IMPUTERS = {"mean": ("mean", None), "median": ("median", None), "most_frequent": ("most_frequent", None),
            "constant": ("constant", 0), "knn": ("knn", None), "none": (None, None)}


def raw_data(name: str):
    """Dane BEZ wstepnego przetwarzania: braki i kolumny tekstowe zostaja."""
    cfg = yaml.safe_load(open(SUITE / name / "config.yaml", encoding="utf-8"))
    df = pd.read_csv(SUITE / name / cfg["dataset_path"])
    target = cfg["target_column"]
    df = df.dropna(subset=[target])
    if len(df) > MAX_ROWS:
        parts = [g.sample(max(2, int(MAX_ROWS * len(g) / len(df))), random_state=0)
                 for _, g in df.groupby(target)]
        df = pd.concat(parts)
    X = df.drop(columns=[target]).reset_index(drop=True)
    y = pd.Series(LabelEncoder().fit_transform(df[target].astype(str))).reset_index(drop=True)
    return X, y


def column_kinds(X):
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat = [c for c in X.columns if c not in num]
    return num, cat


def make_imputer(kind: str):
    if kind == "knn":
        from sklearn.impute import KNNImputer
        return KNNImputer(n_neighbors=5)
    strat, fill = IMPUTERS.get(kind or "median", ("median", None))
    if strat is None:
        return "passthrough"
    return SimpleImputer(strategy=strat, fill_value=fill) if fill is not None else SimpleImputer(strategy=strat)


def build_pipeline(spec: dict, X):
    num, cat = column_kinds(X)
    steps_num = [("imp", make_imputer(spec.get("numeric_imputer", "median")))]
    sc = spec.get("scaler")
    if sc:
        path = resolve(str(sc)) or str(sc)
        steps_num.append(("sc", build_estimator(path, {})))
    enc = (spec.get("categorical_encoder") or "ordinal").lower()
    steps_cat = [("imp", SimpleImputer(strategy="most_frequent"))]
    if cat and enc == "onehot":
        steps_cat.append(("enc", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                               max_categories=20)))
    elif cat:
        steps_cat.append(("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)))
    pre = ColumnTransformer(
        [("num", Pipeline(steps_num), num)] + ([("cat", Pipeline(steps_cat), cat)] if cat else []),
        remainder="drop")

    steps = [("pre", pre)]
    sel = spec.get("selector")
    if isinstance(sel, dict) and sel.get("path"):
        steps.append(("sel", build_estimator(resolve(str(sel["path"])) or str(sel["path"]), sel.get("params"))))
    samp = spec.get("sampler")
    model = spec.get("model") or {}
    est = build_estimator(resolve(str(model.get("path"))) or str(model.get("path")), model.get("params"))
    if isinstance(samp, dict) and samp.get("path"):
        from imblearn.pipeline import Pipeline as ImbPipeline
        s = build_estimator(resolve(str(samp["path"])) or str(samp["path"]), samp.get("params"))
        return ImbPipeline(steps + [("samp", s), ("m", est)])
    return Pipeline(steps + [("m", est)])


def baseline_pipeline(model_name: str, X):
    """Dzisiejszy punkt startowy: najlepszy model sondy + StandardScaler + mediana/porzadkowe."""
    from analysis.screen_datasets import PROBE
    num, cat = column_kinds(X)
    pre = ColumnTransformer(
        [("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num)]
        + ([("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                              ("enc", OrdinalEncoder(handle_unknown="use_encoded_value",
                                                     unknown_value=-1))]), cat)] if cat else []),
        remainder="drop")
    return Pipeline([("pre", pre), ("m", PROBE[model_name]())])


def cv(pipe_factory, X, y, folds) -> float:
    accs = []
    for tr, te in folds:
        p = pipe_factory()
        p.fit(X.iloc[tr], y.iloc[tr])
        accs.append(float((np.asarray(p.predict(X.iloc[te])) == y.iloc[te].to_numpy()).mean()))
    return float(np.mean(accs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--grid", default="results/grid_model_scaler.jsonl")
    ap.add_argument("--out", default="results/start_pipeline.jsonl")
    args = ap.parse_args()

    fixed = {}
    for line in open(args.grid, encoding="utf-8"):
        r = json.loads(line)
        if r.get("best_standard"):
            fixed[r["dataset"]] = (r["best_standard"].split("|")[0], r["best_standard_acc"])
    names = args.datasets or sorted(fixed)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["dataset"] for l in open(out, encoding="utf-8")} if out.exists() else set()
    print(f"pytam o {len(names)} zbiorow ({describe(None)}), {args.n} pipeline'ow na zbior")

    llm = get_llm(None, temperature=0.0)
    rows, tok = [], [0, 0]
    for name in names:
        if name in done or name not in fixed:
            continue
        t0 = time.time()
        try:
            prof = build_profile(name, anon=False)
            raw = llm.invoke(PROMPT.format(profile=prof, n=args.n))
            text = re.sub(r"```(?:json)?", "", raw.content if isinstance(raw.content, str) else str(raw.content))
            ans = json.loads(text[text.find("{"):text.rfind("}") + 1])
            u = getattr(raw, "usage_metadata", None) or {}
            tok[0] += u.get("input_tokens", 0); tok[1] += u.get("output_tokens", 0)
            X, y = raw_data(name)
            folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
        except Exception as exc:
            print(f"{name}: BLAD {type(exc).__name__}: {str(exc)[:90]}", flush=True); continue

        scores, failed = [], []
        for spec in (ans.get("pipelines") or [])[:args.n]:
            try:
                scores.append(round(cv(lambda s=spec: build_pipeline(s, X), X, y, folds), 4))
            except Exception as exc:
                scores.append(None); failed.append(f"{type(exc).__name__}: {str(exc)[:60]}")
        ok = [s for s in scores if s is not None]
        if not ok:
            print(f"{name}: zaden pipeline nie zadzialal ({failed[:1]})", flush=True); continue

        fname, _ = fixed[name]
        try:
            base = round(cv(lambda: baseline_pipeline(fname, X), X, y, folds), 4)
        except Exception as exc:
            print(f"{name}: baseline padl {type(exc).__name__}", flush=True); continue

        row = {"dataset": name, "baseline_model": fname, "baseline_acc": base,
               "llm_scores": scores, "llm_first": scores[0], "llm_best": max(ok),
               "delta_first": None if scores[0] is None else round(scores[0] - base, 4),
               "delta_best": round(max(ok) - base, 4),
               "specs": [{k: v for k, v in (s or {}).items() if k != "why"} for s in (ans.get("pipelines") or [])[:args.n]],
               "failed": failed, "seconds": round(time.time() - t0, 1),
               "reasoning": str(ans.get("reasoning", ""))[:300]}
        rows.append(row)
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        df_ = row["delta_first"]
        print(f"{name:<32} baseline({fname[:12]}) {base:.4f} | LLM#1 {str(scores[0]):>7} "
              f"({'—' if df_ is None else f'{df_:+.4f}'}) | LLM best {max(ok):.4f} ({row['delta_best']:+.4f})"
              + (f" | bledy {len(failed)}" if failed else ""), flush=True)

    if rows:
        f1 = [r["delta_first"] for r in rows if r["delta_first"] is not None]
        bb = [r["delta_best"] for r in rows]
        from scipy import stats
        print(f"\n=== {len(rows)} zbiorow")
        print(f"pierwszy pipeline LLM-a (1 dopasowanie) vs sonda (6 dopasowan): "
              f"srednia {np.mean(f1):+.4f}  mediana {np.median(f1):+.4f}  p={stats.ttest_1samp(f1,0).pvalue:.4f}  "
              f"wygranych {sum(1 for x in f1 if x>0)}/{len(f1)}")
        print(f"najlepszy z {args.n} (={args.n} dopasowan): "
              f"srednia {np.mean(bb):+.4f}  mediana {np.median(bb):+.4f}  p={stats.ttest_1samp(bb,0).pvalue:.4f}  "
              f"wygranych {sum(1 for x in bb if x>0)}/{len(bb)}")
        print(f"tokeny: {tok[0]} in / {tok[1]} out")


if __name__ == "__main__":
    main()

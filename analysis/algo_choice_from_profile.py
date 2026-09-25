"""Czy LLM potrafi dobrac algorytm z charakterystyki zbioru — tak jak robi to czlowiek?

Pytanie postawione wprost: czlowiek patrzy na n, p, typy cech, balans klas, skosnosc,
liniowosc — i stawia hipoteze, ktory model wygra. Potem sprawdza pomiarem. Ten skrypt mierzy
**jak dobra jest sama hipoteza**, bez pomiaru.

Procedura:
  1. dla kazdego zbioru budujemy PROFIL (metacechy + rozklady + typy + znaczenia kolumn),
  2. jedno wywolanie LLM-a: "uszereguj 6 modeli sondy od najlepszego";
  3. porownanie z PRAWDA ZMIERZONA (results/screen_cc18.csv: wyniki wszystkich 6 modeli).

Mierzone:
  top1        czy wskazany model jest faktycznie najlepszy
  top3        czy faktycznie najlepszy jest w pierwszej trojce LLM-a
  strata      accuracy(wybor LLM) - accuracy(najlepszy) — ile kosztuje zaufanie hipotezie
  strata_top3 to samo, gdy z trojki LLM-a wybierze pomiar (tak dziala skrocona sonda)
  korelacja   Spearman miedzy rankingiem LLM-a a zmierzonym

Warianty (flaga --anon): z nazwami kolumn i bez. Roznica = wklad semantyki w dobor modelu.

Uzycie: python -m analysis.algo_choice_from_profile [--limit 60] [--anon] [--out results/algo_choice.jsonl]
"""

import argparse
import csv
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from dotenv import load_dotenv

from mlagents.llm import describe, get_llm

load_dotenv()          # klucze API jak w experiments/run_controller_study.py
from mlagents.meta.features import extract_meta_features

warnings.filterwarnings("ignore")
SUITE = Path("data/suites/cc18")
SCREEN = Path("results/screen_cc18.csv")
MODELS = ["LogisticRegression", "SVC", "KNeighbors", "RandomForest", "ExtraTrees", "HistGB"]

PROMPT = """You are an experienced ML practitioner choosing a model for a tabular dataset.

You may NOT run anything. Decide from the dataset profile alone, the way a practitioner forms
a hypothesis before validating it.

{profile}

Candidate models (each will be fitted inside a pipeline with StandardScaler, default
hyperparameters, stratified 5-fold CV, accuracy):
  LogisticRegression, SVC (RBF), KNeighbors, RandomForest, ExtraTrees, HistGB

Rank ALL SIX from most to least likely to win on THIS dataset. Justify from the profile
(sample-to-feature ratio, feature types, class balance, linear separability, noise), not from
general reputation.

Return ONLY JSON:
{{"ranking": ["<best>", "<2nd>", "<3rd>", "<4th>", "<5th>", "<6th>"],
  "reasoning": "two sentences referring to concrete numbers from the profile"}}
"""


def build_profile(name: str, anon: bool, max_rows: int = 5000) -> str:
    cfg = yaml.safe_load(open(SUITE / name / "config.yaml", encoding="utf-8"))
    df = pd.read_csv(SUITE / name / cfg["dataset_path"])
    target = cfg["target_column"]
    df = df.dropna(subset=[target])
    if len(df) > max_rows:
        df = df.sample(max_rows, random_state=0)
    X, y = df.drop(columns=[target]), df[target]
    meta = extract_meta_features(df, target)

    lines = []
    if not anon:
        lines.append(f"Dataset: {name}")
    lines.append(f"Rows: {len(df)}   Features: {X.shape[1]}   Classes: {y.nunique()}   "
                 f"rows/features = {len(df) / max(X.shape[1], 1):.1f}")
    freq = y.value_counts(normalize=True)
    lines.append(f"Class balance: min/max = {freq.min() / freq.max():.2f}, "
                 f"normalised entropy = {meta['class_entropy']:.2f}")
    num = X.select_dtypes(include=[np.number]); cat = X.columns.difference(num.columns)
    lines.append(f"Numeric columns: {num.shape[1]}, non-numeric: {len(cat)}, "
                 f"missing values: {100 * meta['pct_missing']:.1f}%")
    lines.append(f"Mean |correlation| between numeric features: {meta['mean_abs_corr']:.2f}")
    lines.append(f"Landmarks (accuracy): decision stump {meta['landmark_stump']:.3f}, "
                 f"naive Bayes {meta['landmark_nb']:.3f}")
    # rozklady: skosnosc, kurtoza, liczba poziomow, odstajace
    if num.shape[1]:
        sk = num.skew(numeric_only=True).abs()
        out = ((num - num.mean()).abs() > 3 * num.std()).mean().mean()
        disc = sum(1 for c in num.columns if num[c].nunique() <= 10)
        lines.append(f"Numeric feature distributions: median |skew| = {sk.median():.2f}, "
                     f"max |skew| = {sk.max():.2f}, share of values beyond 3 sd = {100 * out:.1f}%, "
                     f"columns with <=10 distinct values: {disc}/{num.shape[1]}")
        wide = (num.max() - num.min()).replace(0, np.nan)
        lines.append(f"Feature scales differ by a factor of about {float(wide.max() / wide.min()):.0f} "
                     f"(max range / min range)")
    # duplikaty i sprzeczne etykiety
    key = X.astype(str).agg("|".join, axis=1)
    g = pd.DataFrame({"k": key, "y": y}).groupby("k")["y"]
    dup = [s for _, s in g if len(s) > 1]
    n_dup = sum(len(s) for s in dup)
    wrong = sum(len(s) - s.value_counts().iloc[0] for s in dup)
    lines.append(f"Rows with an exact duplicate: {n_dup} ({100 * n_dup / len(df):.1f}%), "
                 f"of those carrying a conflicting label: {wrong}")
    # znaczenia kolumn tylko w wariancie z nazwami
    if not anon:
        from mlagents.tools.impl.analysis_tools import _parse_meanings
        mean = _parse_meanings(cfg.get("dataset_description", "") or "", list(X.columns))
        names = ", ".join(list(X.columns)[:15]) + ("…" if X.shape[1] > 15 else "")
        lines.append(f"Column names: {names}")
        if mean:
            lines.append("Column meanings from the description: "
                         + ", ".join(f"{k}={v}" for k, v in list(mean.items())[:10]))
        desc = (cfg.get("dataset_description") or "").strip()
        if desc:
            lines.append("Dataset description (head): " + desc[:500].replace("\n", " "))
    return "\n".join(lines)


def ask(llm, profile: str) -> dict:
    raw = llm.invoke(PROMPT.format(profile=profile))
    text = raw.content if isinstance(raw.content, str) else str(raw.content)
    if "```" in text:
        text = re.sub(r"```(?:json)?", "", text)
    text = text[text.find("{"):text.rfind("}") + 1]
    out = json.loads(text)
    rank = [m for m in out.get("ranking", []) if m in MODELS]
    rank += [m for m in MODELS if m not in rank]          # dopelnienie, gdy model pominal cos
    out["ranking"] = rank[:len(MODELS)]
    usage = getattr(raw, "usage_metadata", None) or {}
    out["tokens"] = (usage.get("input_tokens", 0), usage.get("output_tokens", 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--anon", action="store_true", help="profil bez nazw kolumn i opisu")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--out", default="results/algo_choice.jsonl")
    args = ap.parse_args()

    truth = {}
    for r in csv.DictReader(open(SCREEN, encoding="utf-8")):
        scores = {}
        for m in MODELS:
            v = r.get(f"probe_{m}")
            try:
                scores[m] = float(v)
            except (TypeError, ValueError):
                pass
        if len(scores) == len(MODELS):
            truth[r["dataset"]] = scores
    names = args.datasets or sorted(truth)[:args.limit]
    print(f"{len(truth)} zbiorow z pelna prawda zmierzona; pytam o {len(names)} "
          f"({describe('target_agent') if False else describe(None)}, anon={args.anon})")

    llm = get_llm(None, temperature=0.0)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    rows, tok = [], [0, 0]
    for name in names:
        if name not in truth:
            continue
        try:
            prof = build_profile(name, args.anon)
            ans = ask(llm, prof)
        except Exception as exc:
            print(f"{name}: BLAD {type(exc).__name__}: {str(exc)[:80]}")
            continue
        sc = truth[name]
        best = max(sc, key=sc.get)
        pick = ans["ranking"][0]
        top3 = ans["ranking"][:3]
        best_of_top3 = max(top3, key=lambda m: sc[m])
        row = {"dataset": name, "anon": args.anon, "ranking": ans["ranking"],
               "measured_best": best, "measured": sc,
               "top1_hit": pick == best, "top3_hit": best in top3,
               "loss_top1": round(sc[pick] - sc[best], 4),
               "loss_top3": round(sc[best_of_top3] - sc[best], 4),
               "spearman": round(float(stats.spearmanr(
                   [-i for i in range(len(MODELS))],
                   [sc[m] for m in ans["ranking"]]).statistic), 3),
               "reasoning": str(ans.get("reasoning", ""))[:400]}
        rows.append(row)
        tok[0] += ans["tokens"][0]; tok[1] += ans["tokens"][1]
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{name:<36} LLM: {pick:<20} zmierzony: {best:<20} "
              f"top1={'TAK' if row['top1_hit'] else 'nie'} top3={'TAK' if row['top3_hit'] else 'nie'} "
              f"strata={row['loss_top1']:+.4f} (z top3 {row['loss_top3']:+.4f})", flush=True)

    if rows:
        print(f"\n=== {len(rows)} zbiorow, anon={args.anon}")
        print(f"top-1 trafien: {100 * np.mean([r['top1_hit'] for r in rows]):.0f}%   "
              f"top-3 trafien: {100 * np.mean([r['top3_hit'] for r in rows]):.0f}%")
        print(f"srednia strata przy zaufaniu top-1: {np.mean([r['loss_top1'] for r in rows]):+.4f}   "
              f"przy pomiarze top-3: {np.mean([r['loss_top3'] for r in rows]):+.4f}")
        print(f"mediana korelacji rangowej: {np.median([r['spearman'] for r in rows]):+.2f}")
        print(f"tokeny: {tok[0]} in / {tok[1]} out")


if __name__ == "__main__":
    main()

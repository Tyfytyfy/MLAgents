"""
Szacuje trudność zbiorów w zestawie i liczy ich metacechy — do wyboru podzbioru
do eksperymentów bez uruchamiania agenta (czyli bez kosztów API).

Trudność = accuracy lasu losowego w 10-fold CV z shuffle (ten sam protokół, co kod generowany
przez agenta). To nie jest state of the art, tylko
tani sufit odniesienia: zbiory, na których las losowy dostaje 0,99, nie mają miejsca
na poprawę i nie nadają się do badania kontrolerów pętli poprawy.

Użycie:
    python -m analysis.suite_difficulty cc18
    python -m analysis.suite_difficulty cc18 --max-cells 5000000 --out results/cc18_difficulty.csv
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlagents.meta.features import extract_meta_features
from mlagents.paths import RESULTS_DIR, SUITE_CC18, SUITE_CTR23, SUITE_MGR26

warnings.filterwarnings("ignore")

SUITES = {"cc18": SUITE_CC18, "ctr23": SUITE_CTR23, "mgr_26": SUITE_MGR26}

PROBE_ROW_LIMIT = 5000      # podpróbkowanie, żeby sondaż był tani
PROBE_TREES = 100


def probe(df: pd.DataFrame, target: str, seed: int = 0) -> tuple[float, float]:
    """Accuracy lasu losowego w 3-fold CV + accuracy klasy większościowej."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.preprocessing import OrdinalEncoder

    y = df[target]
    X = df.drop(columns=[target])

    majority = float(y.value_counts(normalize=True).max())

    # klasy z mniej niż 3 przykładami psują 3-fold — odrzucamy je z sondażu
    counts = y.value_counts()
    rare = counts[counts < 3].index
    if len(rare):
        keep = ~y.isin(rare)
        X, y = X[keep.to_numpy()], y[keep.to_numpy()]
    if y.nunique() < 2:
        return float("nan"), majority

    if len(X) > PROBE_ROW_LIMIT:
        idx = np.random.RandomState(seed).choice(len(X), PROBE_ROW_LIMIT, replace=False)
        X, y = X.iloc[idx], y.iloc[idx]

    cat = [c for c in X.columns if X[c].dtype == object or str(X[c].dtype) == "category"]
    if cat:
        X = X.copy()
        X[cat] = OrdinalEncoder(handle_unknown="use_encoded_value",
                                unknown_value=-1).fit_transform(X[cat].astype(str))
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median(numeric_only=True)).fillna(0.0)

    model = RandomForestClassifier(n_estimators=PROBE_TREES, random_state=seed, n_jobs=-1)
    try:
        # protokół musi być ten sam co w kodzie generowanym przez agenta:
        # StratifiedKFold(shuffle=True). Bez shuffle wynik bywa drastycznie niższy
        # (np. vowel: 0.58 bez shuffle vs 0.97 z shuffle), bo dane bywają uporządkowane.
        cv = StratifiedKFold(n_splits=min(10, int(y.value_counts().min())), shuffle=True, random_state=seed)
        acc = float(np.mean(cross_val_score(model, X, y, cv=cv, scoring="accuracy")))
    except Exception:
        acc = float("nan")
    return acc, majority


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suite", choices=sorted(SUITES))
    ap.add_argument("--max-cells", type=int, default=5_000_000,
                    help="pomiń zbiory większe niż tyle komórek (domyślnie 5 mln — odsiewa zbiory obrazowe)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    suite_dir = SUITES[args.suite]
    out_path = Path(args.out) if args.out else RESULTS_DIR / f"{args.suite}_difficulty.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dirs = sorted(d for d in suite_dir.iterdir() if d.is_dir() and (d / "config.yaml").exists())
    print(f"{args.suite}: {len(dirs)} zbiorów\n", flush=True)

    rows = []
    for i, d in enumerate(dirs, 1):
        cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
        csv = d / cfg["dataset_path"]
        try:
            df = pd.read_csv(csv)
        except Exception as e:
            print(f"[{i}/{len(dirs)}] BŁĄD {d.name}: {e}", flush=True)
            continue

        cells = df.shape[0] * df.shape[1]
        if args.max_cells and cells > args.max_cells:
            print(f"[{i}/{len(dirs)}] POMIJAM {d.name} ({cells/1e6:.0f} mln komórek)", flush=True)
            continue

        target = cfg.get("target_column")
        if target not in df.columns:
            target = df.columns[-1]

        t0 = time.time()
        acc, majority = probe(df, target)
        meta = extract_meta_features(df, target)

        rows.append({
            "dataset": d.name, "n": df.shape[0], "p": df.shape[1] - 1,
            "rf_accuracy": acc, "majority_class": majority,
            "headroom": (1 - acc) if acc == acc else np.nan,
            "lift_over_majority": (acc - majority) if acc == acc else np.nan,
            **meta,
        })
        print(f"[{i}/{len(dirs)}] {d.name:34} rf={acc:.4f}  większość={majority:.3f}  "
              f"({time.time()-t0:.0f}s)", flush=True)

    out = pd.DataFrame(rows).sort_values("rf_accuracy")
    out.to_csv(out_path, index=False)
    print(f"\nZapisano: {out_path}  ({len(out)} zbiorów)")


if __name__ == "__main__":
    main()

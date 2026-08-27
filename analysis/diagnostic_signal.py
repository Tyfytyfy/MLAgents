"""
Test 0: czy cechy diagnostyczne stanu modelu przewidują nagrodę poszczególnych strategii.

Odtwarza z zapisanych przebiegów trójki (stan przed decyzją, wybrana strategia, otrzymana
nagroda) i sprawdza, czy istnieje korelacja między diagnostyką a opłacalnością strategii.
Całkowicie offline — zero wywołań API.

Parowanie w czasie (zgodnie z tym, co robi improvement_agent):
    metrics_iteration_t   -> stan widziany przy podejmowaniu decyzji w iteracji t
    selected_strategy[t]  -> strategia wybrana na podstawie tego stanu
    reward[t+1]           -> nagroda zaksięgowana za tę strategię w następnej iteracji

Użycie:
    python -m analysis.diagnostic_signal
    python -m analysis.diagnostic_signal --study results/controller_study/20260825_125829
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlagents.paths import RESULTS_DIR

STUDY_DIR = RESULTS_DIR / "controller_study"

# cecha -> strategie, dla których ma być diagnostyczna (hipoteza do sprawdzenia)
HIPOTEZY = {
    "acc_minus_f1":   ["class_balancing"],
    "prec_rec_gap":   ["class_balancing"],
    "fold_std":       ["feature_selection", "scaling_method"],
    "fold_min_gap":   ["feature_selection", "ALGORITHM_SELECTION"],
    "times_tried":    ["HYPERPARAMETERS", "ALGORITHM_SELECTION"],
}


def latest_study() -> Path:
    studies = [d for d in STUDY_DIR.iterdir() if d.is_dir() and any(d.glob("runs*.jsonl"))]
    if not studies:
        raise FileNotFoundError(f"Brak badań w {STUDY_DIR}")
    return max(studies, key=lambda d: d.stat().st_mtime)


def diagnostics(metrics: dict) -> dict | None:
    """Cechy diagnostyczne liczone z metryk jednej iteracji."""
    folds = metrics.get("folds") or []
    if not folds:
        return None
    acc = np.array([f.get("accuracy", 0.0) for f in folds], dtype=float)
    a = float(metrics.get("accuracy", 0.0))
    return {
        "accuracy":      a,
        "acc_minus_f1":  a - float(metrics.get("f1_score", 0.0)),
        "prec_rec_gap":  abs(float(metrics.get("precision", 0.0)) - float(metrics.get("recall", 0.0))),
        "fold_std":      float(acc.std()),
        "fold_min_gap":  a - float(acc.min()),
    }


def collect(study: Path) -> pd.DataFrame:
    rows = []
    for log in (study / "solutions").rglob("strategy_log.jsonl"):
        d = log.parent
        metrics = {}
        for f in d.glob("metrics_iteration_*.json"):
            try:
                j = json.load(open(f))
            except Exception:
                continue
            if j.get("status") == "success":
                metrics[int(f.stem.split("_")[-1])] = j.get("metrics", {})

        selected, reward = {}, {}
        for line in log.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            t = r.get("iteration")
            if "selected_strategy" in r:
                selected[t] = r["selected_strategy"]
            if "reward" in r:
                reward[t] = (r.get("executed_strategy"), r["reward"])

        tried = {}
        for t in sorted(selected):
            strat = selected[t]
            nxt = reward.get(t + 1)
            # nagroda w t+1 musi dotyczyć strategii wybranej w t
            if not nxt or nxt[0] != strat:
                tried[strat] = tried.get(strat, 0) + 1
                continue
            diag = diagnostics(metrics.get(t, {}))
            if diag is None:
                tried[strat] = tried.get(strat, 0) + 1
                continue
            rows.append({
                "arm": d.parent.name, "dataset": d.name, "iteration": t,
                "strategy": strat, "reward": nxt[1],
                "times_tried": tried.get(strat, 0),
                **diag,
            })
            tried[strat] = tried.get(strat, 0) + 1
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", default=None)
    ap.add_argument("--min-n", type=int, default=8, help="minimalna liczba par do raportowania")
    args = ap.parse_args()

    study = Path(args.study) if args.study else latest_study()
    df = collect(study)
    print(f"Badanie: {study}")
    print(f"Odtworzonych par (stan -> strategia -> nagroda): {len(df)}\n")
    if df.empty:
        print("Brak danych.")
        return

    print("Ile par na strategię:")
    print(df.strategy.value_counts().to_string(), "\n")

    feats = ["acc_minus_f1", "prec_rec_gap", "fold_std", "fold_min_gap", "times_tried", "accuracy"]

    print("=" * 78)
    print("KORELACJA cechy z nagrodą, osobno dla każdej strategii")
    print("(dodatnia = im wyższa cecha, tym bardziej opłaca się ta strategia)")
    print("=" * 78)
    print(f"\n{'strategia':22} {'n':>4} " + " ".join(f"{f[:12]:>13}" for f in feats))
    for strat, g in df.groupby("strategy"):
        if len(g) < args.min_n:
            print(f"{strat:22} {len(g):>4}   (za mało par)")
            continue
        cells = []
        for f in feats:
            if g[f].nunique() < 2:
                cells.append(f"{'stała':>13}")
            else:
                r = g[f].corr(g["reward"])
                mark = "*" if abs(r) >= 0.30 else " "
                cells.append(f"{r:>12.3f}{mark}")
        print(f"{strat:22} {len(g):>4} " + " ".join(cells))

    print("\n* = |korelacja| >= 0.30\n")

    print("=" * 78)
    print("WERYFIKACJA HIPOTEZ (czy cecha działa tam, gdzie zakładaliśmy)")
    print("=" * 78)
    for feat, strategies in HIPOTEZY.items():
        for strat in strategies:
            g = df[df.strategy == strat]
            if len(g) < args.min_n or g[feat].nunique() < 2:
                print(f"  {feat:14} -> {strat:22} n={len(g):>3}  za mało danych")
                continue
            r = g[feat].corr(g["reward"])
            verdict = "POTWIERDZONA" if abs(r) >= 0.30 else "brak sygnału"
            print(f"  {feat:14} -> {strat:22} n={len(g):>3}  r={r:+.3f}   {verdict}")

    out = study / "diagnostic_signal.csv"
    df.to_csv(out, index=False)
    print(f"\nZapisano pary do: {out}")


if __name__ == "__main__":
    main()

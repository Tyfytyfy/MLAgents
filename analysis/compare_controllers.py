"""
Porównanie ramion badania kontrolerów (wyjście experiments/run_controller_study.py).

Produkuje:
  - tabelę wyników per (ramię, zbiór): średnia i odchylenie metryki głównej po seedach
  - porównanie parami (ten sam zbiór, ten sam seed) + test Wilcoxona
  - krzywe zbieżności: najlepsza wartość do iteracji k
  - rozkład wybieranych strategii per ramię i zbiór  (analiza jakościowa polityki, B3)
  - koszt: tokeny i udane/nieudane wykonania kodu

Użycie:
    python -m analysis.compare_controllers                     # najnowsze badanie
    python -m analysis.compare_controllers --study <katalog>
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlagents.paths import RESULTS_DIR

STUDY_DIR = RESULTS_DIR / "controller_study"


def latest_study() -> Path:
    studies = [d for d in STUDY_DIR.iterdir() if d.is_dir() and any(d.glob("runs*.jsonl"))]
    if not studies:
        raise FileNotFoundError(f"Brak badań z runs.jsonl w {STUDY_DIR}")
    return max(studies, key=lambda d: d.stat().st_mtime)


def load_runs(study: Path) -> pd.DataFrame:
    """Scala runs.jsonl oraz runs_<tag>.jsonl (procesy puszczane równolegle)."""
    rows = []
    for f in sorted(study.glob("runs*.jsonl")):
        rows += [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    return pd.DataFrame(rows)


def load_strategy_logs(study: Path) -> pd.DataFrame:
    rows = []
    for f in (study / "solutions").rglob("strategy_log.jsonl"):
        arm_seed = f.parent.parent.name           # np. lints_seed0
        arm, _, seed = arm_seed.rpartition("_seed")
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            r["arm"] = arm or arm_seed
            r["seed"] = int(seed) if seed.isdigit() else r.get("seed")
            r["dataset"] = f.parent.name
            rows.append(r)
    return pd.DataFrame(rows)


def convergence(df: pd.DataFrame) -> pd.DataFrame:
    """Najlepsza wartość osiągnięta do iteracji k, uśredniona po seedach."""
    out = []
    for (arm, ds), g in df.groupby(["arm", "dataset"]):
        curves = []
        for hist in g["value_history"]:
            h = [v for v in (hist or []) if v is not None]
            if h:
                curves.append(np.maximum.accumulate(h))
        if not curves:
            continue
        L = max(len(c) for c in curves)
        padded = np.array([np.pad(c, (0, L - len(c)), mode="edge") for c in curves])
        for k in range(L):
            out.append({"arm": arm, "dataset": ds, "iteracja": k + 1,
                        "best_do_k": padded[:, k].mean()})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", default=None)
    ap.add_argument("--metric", default="best_value")
    args = ap.parse_args()

    study = Path(args.study) if args.study else latest_study()
    print(f"Badanie: {study}\n")

    runs = load_runs(study)
    ok = runs[runs["status"] == "success"].copy()
    errors = runs[runs["status"] != "success"]
    if len(errors):
        print(f"UWAGA: {len(errors)} przebiegów zakończonych błędem:")
        for _, r in errors.iterrows():
            print(f"  {r['arm']} seed={r['seed']} {r['dataset']}: {str(r.get('error'))[:100]}")
        print()
    if ok.empty:
        print("Brak udanych przebiegów.")
        return

    m = args.metric
    ok[m] = pd.to_numeric(ok[m], errors="coerce")

    print("=" * 78)
    print("WYNIK GŁÓWNY — metryka:", m)
    print("=" * 78)
    pivot = ok.pivot_table(index="dataset", columns="arm", values=m, aggfunc=["mean", "std", "count"])
    print(pivot.to_string(float_format=lambda x: f"{x:.4f}"))

    print("\n--- średnia po wszystkich zbiorach ---")
    print(ok.groupby("arm")[m].agg(["mean", "std", "count"]).to_string(float_format=lambda x: f"{x:.4f}"))

    # --- porównanie parami: ten sam (zbiór, seed) w obu ramionach ---
    arms = sorted(ok["arm"].unique())
    if len(arms) >= 2:
        print("\n" + "=" * 78)
        print("PORÓWNANIE PARAMI (ten sam zbiór i seed)")
        print("=" * 78)
        for i in range(len(arms)):
            for j in range(i + 1, len(arms)):
                a, b = arms[i], arms[j]
                pa = ok[ok["arm"] == a].set_index(["dataset", "seed"])[m]
                pb = ok[ok["arm"] == b].set_index(["dataset", "seed"])[m]
                common = pa.index.intersection(pb.index)
                if len(common) == 0:
                    continue
                va, vb = pa.loc[common].to_numpy(), pb.loc[common].to_numpy()
                diff = vb - va
                wins = int((diff > 0).sum()); losses = int((diff < 0).sum()); ties = int((diff == 0).sum())
                print(f"\n  {b} vs {a}   (n={len(common)} par)")
                print(f"    średnia różnica : {diff.mean():+.4f}  (mediana {np.median(diff):+.4f})")
                print(f"    bilans          : {wins} wygranych / {losses} przegranych / {ties} remisów")
                if len(common) >= 6 and np.any(diff != 0):
                    try:
                        from scipy.stats import wilcoxon
                        stat, p = wilcoxon(va, vb)
                        print(f"    Wilcoxon        : stat={stat:.1f}, p={p:.4f}"
                              f"{'  (istotne przy 0.05)' if p < 0.05 else '  (nieistotne)'}")
                    except Exception as e:
                        print(f"    Wilcoxon        : nieobliczalny ({e})")
                else:
                    print(f"    Wilcoxon        : pomijam — za mało par (n={len(common)}, potrzeba >=6)")

    # --- koszt ---
    print("\n" + "=" * 78)
    print("KOSZT I STABILNOŚĆ")
    print("=" * 78)
    cost = ok.groupby("arm").agg(
        tokeny=("total_tokens", "mean"),
        udane_wykonania=("successful_executions", "mean"),
        bledne_wykonania=("failed_executions", "mean"),
        iteracje=("iterations", "mean"))
    print(cost.to_string(float_format=lambda x: f"{x:.1f}"))

    # --- zbieżność ---
    conv = convergence(ok)
    if not conv.empty:
        print("\n" + "=" * 78)
        print("ZBIEŻNOŚĆ — najlepsza wartość do iteracji k (średnia po seedach)")
        print("=" * 78)
        for ds, g in conv.groupby("dataset"):
            print(f"\n  {ds}")
            print(g.pivot(index="iteracja", columns="arm", values="best_do_k")
                   .to_string(float_format=lambda x: f"{x:.4f}"))

    # --- polityka kontrolera ---
    logs = load_strategy_logs(study)
    if not logs.empty and "selected_strategy" in logs:
        print("\n" + "=" * 78)
        print("POLITYKA — które strategie wybiera które ramię (udział wyborów)")
        print("=" * 78)
        sel = logs.dropna(subset=["selected_strategy"])
        tab = (sel.groupby(["arm", "dataset"])["selected_strategy"]
                  .value_counts(normalize=True).unstack(fill_value=0))
        print(tab.to_string(float_format=lambda x: f"{x:.2f}"))

        if "reward" in logs:
            print("\n--- średnia nagroda per strategia i ramię ---")
            rew = logs.dropna(subset=["executed_strategy", "reward"])
            if not rew.empty:
                print(rew.pivot_table(index="executed_strategy", columns="arm", values="reward",
                                      aggfunc=["mean", "count"]).to_string(float_format=lambda x: f"{x:.3f}"))

    # --- zapis ---
    out = study / "comparison.md"
    lines = ["# Porównanie kontrolerów\n", f"Badanie: `{study.name}`\n",
             f"\n## Wynik główny ({m})\n", pivot.to_markdown(floatfmt=".4f"),
             "\n\n## Średnia po zbiorach\n",
             ok.groupby("arm")[m].agg(["mean", "std", "count"]).to_markdown(floatfmt=".4f"),
             "\n\n## Koszt\n", cost.to_markdown(floatfmt=".1f")]
    if not logs.empty and "selected_strategy" in logs:
        lines += ["\n\n## Polityka kontrolera\n", tab.to_markdown(floatfmt=".2f")]
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nZapisano: {out}")


if __name__ == "__main__":
    main()

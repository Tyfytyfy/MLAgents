"""
Porównanie wariantów funkcji nagrody na zapisanych przebiegach — offline, bez API.

Kryterium: dobra nagroda dla bandyty to taka, w której WYBÓR STRATEGII tłumaczy istotną
część wariancji nagrody. Jeśli nie tłumaczy nic, żaden kontroler się nie nauczy, bo nagroda
nie zależy od tego, co wybrał.

Miara: eta-kwadrat liczone WEWNĄTRZ zbioru (żeby różnice między zbiorami nie zdominowały),
porównane z poziomem losowym uzyskanym przez permutację etykiet strategii.

Użycie:
    python -m analysis.reward_variants
    python -m analysis.reward_variants --study results/controller_study/20260825_125829
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlagents.paths import RESULTS_DIR, SUITE_CC18

STUDY_DIR = RESULTS_DIR / "controller_study"
CEILING = 1.0


def latest_study() -> Path:
    studies = [d for d in STUDY_DIR.iterdir() if d.is_dir() and any(d.glob("runs*.jsonl"))]
    if not studies:
        raise FileNotFoundError(f"Brak badań w {STUDY_DIR}")
    return max(studies, key=lambda d: d.stat().st_mtime)


def collect(study: Path) -> pd.DataFrame:
    """Wyciąga z logów: strategia, wynik po jej wykonaniu, rekord sprzed niej."""
    rows = []
    for log in (study / "solutions").rglob("strategy_log.jsonl"):
        run_id = f"{log.parent.parent.name}/{log.parent.name}"
        seen = []                       # historia wyników w tym przebiegu
        for line in log.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "reward" not in r:
                continue
            cur = r.get("current_value")
            rec = r.get("best_value")    # rekord PRZED tą iteracją (po poprawce)
            if cur is None or rec is None:
                continue
            rows.append({
                "run": run_id, "dataset": log.parent.name, "iteration": r["iteration"],
                "strategy": r["executed_strategy"], "current": float(cur),
                "record_before": float(rec), "reward_obecna": float(r["reward"]),
                "hist": list(seen),
            })
            seen.append(float(cur))
    return pd.DataFrame(rows)


def add_variants(df: pd.DataFrame, baselines: dict) -> pd.DataFrame:
    df = df.copy()

    # A: jaka część pozostałego zapasu została domknięta
    denom = (CEILING - df.record_before).clip(lower=1e-6)
    df["A_zapas"] = ((df.current - df.record_before) / denom).clip(-1, 1)

    # B: pozycja wyniku w rankingu dotychczasowych wyników przebiegu
    def kwantyl(row):
        h = row["hist"]
        if not h:
            return 0.0
        return 2.0 * (sum(1 for v in h if v < row["current"]) / len(h)) - 1.0
    df["B_kwantyl"] = df.apply(kwantyl, axis=1)

    # C: względem stałego baseline'u zewnętrznego (TabPFN)
    base = df.dataset.map(baselines)
    df["C_baseline"] = ((df.current - base) / (CEILING - base).clip(lower=1e-6)).clip(-1, 1)

    # D: wariant A bez obcinania premii/kar, ale z karą za faktyczną stagnację
    #    (kara dopiero gdy wynik jest gorszy od rekordu, nie gdy go wyrównuje)
    df["D_zapas_lagodna"] = np.where(df.current >= df.record_before,
                                     df["A_zapas"], df["A_zapas"] * 0.5)
    return df


def eta2_within(df: pd.DataFrame, col: str) -> float:
    """Ile wariancji nagrody tłumaczy wybór strategii, licząc wewnątrz każdego zbioru."""
    between = within = 0.0
    for _, g in df.groupby("dataset"):
        m = g[col].mean()
        for _, gg in g.groupby("strategy"):
            between += len(gg) * (gg[col].mean() - m) ** 2
            within += ((gg[col] - gg[col].mean()) ** 2).sum()
    total = between + within
    return between / total if total > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", default=None)
    ap.add_argument("--perms", type=int, default=500)
    args = ap.parse_args()

    study = Path(args.study) if args.study else latest_study()
    df = collect(study)
    print(f"Badanie: {study}")
    print(f"Iteracji z nagrodą: {len(df)}, przebiegów: {df.run.nunique()}\n")

    baselines = {}
    for ds in df.dataset.unique():
        cfg = yaml.safe_load((SUITE_CC18 / ds / "config.yaml").read_text(encoding="utf-8"))
        # reference_metrics to baseline PODBITY o 10% — cofamy podbicie
        baselines[ds] = float(cfg["reference_metrics"]["accuracy"]) / 1.10
    print("baseline TabPFN: " + ", ".join(f"{k}={v:.4f}" for k, v in baselines.items()) + "\n")

    df = add_variants(df, baselines)
    variants = ["reward_obecna", "A_zapas", "B_kwantyl", "C_baseline", "D_zapas_lagodna"]

    rng = np.random.RandomState(0)
    print("=" * 84)
    print("ILE WARIANCJI NAGRODY TŁUMACZY WYBÓR STRATEGII")
    print("=" * 84)
    print(f"\n{'wariant':20} {'eta^2':>8} {'losowo':>8} {'iloraz':>8} | "
          f"{'% dodatnich':>12} {'średnia':>9} {'odch.':>7}")
    for v in variants:
        e = eta2_within(df, v)
        null = []
        for _ in range(args.perms):
            d2 = df.copy()
            d2["strategy"] = d2.groupby("dataset")["strategy"].transform(
                lambda s: rng.permutation(s.to_numpy()))
            null.append(eta2_within(d2, v))
        base_lvl = float(np.mean(null))
        print(f"{v:20} {e:8.4f} {base_lvl:8.4f} {e/base_lvl:8.2f} | "
              f"{(df[v] > 0).mean():11.1%} {df[v].mean():+9.3f} {df[v].std():7.3f}")

    print("\n  eta^2  = udział wariancji wyjaśniony przez strategię (wewnątrz zbioru)")
    print("  losowo = ten sam wskaźnik po przetasowaniu etykiet strategii")
    print("  iloraz = ile razy więcej niż przypadek; 1.0 oznacza brak sygnału\n")

    out = study / "reward_variants.csv"
    df.drop(columns=["hist"]).to_csv(out, index=False)
    print(f"Zapisano: {out}")


if __name__ == "__main__":
    main()

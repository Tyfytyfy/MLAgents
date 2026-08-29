"""
Który kształt nagrody niesie najwięcej informacji o wyborze strategii?

Kryterium: dobra nagroda dla bandyty to taka, w której WYBÓR STRATEGII tłumaczy istotną
część wariancji nagrody. Miara: eta-kwadrat liczone wewnątrz zbioru (żeby nie mierzyć
różnic między zbiorami), porównane z poziomem uzyskanym przez permutację etykiet strategii.

Wcześniejsze porównanie (analysis/reward_variants.py) liczyliśmy na przebiegach
z wyciekiem danych i z trzema różnymi protokołami walidacji naraz. Ten skrypt używa
przebiegu po naprawach: jeden protokół, zero wykonanego wycieku.

Zmierzona wada obecnej nagrody `headroom`: mianownikiem jest zapas nad rekordem, więc
kary saturują się na -1, a nagrody nie sięgają +0,2. Na 98 nagród użytych do uczenia
71% było ujemnych. Kandydaci poniżej są konstruowane tak, żeby tę asymetrię usunąć.

Użycie:
    python -m analysis.reward_design
    python -m analysis.reward_design --run results/controller_study/20260829_001705
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlagents.paths import RESULTS_DIR

CEILING = 1.0
N_PERMUTATIONS = 200


def load_records(run_dir: Path) -> pd.DataFrame:
    rows = []
    for log in run_dir.rglob("strategy_log.jsonl"):
        dataset = log.parent.name
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if "reward" not in rec or rec.get("metrics_missing"):
                continue
            rows.append({"dataset": dataset, "seed": rec.get("seed"),
                         "iteration": rec.get("iteration"),
                         "strategy": rec.get("executed_strategy"),
                         "current": rec.get("current_value"),
                         "best_before": rec.get("best_value")})
    df = pd.DataFrame(rows).dropna(subset=["strategy", "current", "best_before"])
    return df.sort_values(["dataset", "seed", "iteration"]).reset_index(drop=True)


# --- kandydaci -------------------------------------------------------------
# Każdy dostaje kolumnę delta = current - best_before oraz kontekst przebiegu.

def r_headroom(g: pd.DataFrame) -> np.ndarray:
    """Obecna. Mianownik = zapas nad rekordem; asymetryczna."""
    zapas = np.maximum(CEILING - g.best_before, 1e-6)
    return np.clip(g.delta / zapas, -1.0, 1.0)


def r_symmetric_scale(g: pd.DataFrame) -> np.ndarray:
    """Ta sama skala dla zysków i strat: odchylenie wyników w tym przebiegu."""
    s = max(float(g.current.std()), 1e-3)
    return np.clip(g.delta / (2.0 * s), -1.0, 1.0)


def r_delta_rank(g: pd.DataFrame) -> np.ndarray:
    """Ranga przyrostu wśród przyrostów w tym przebiegu, przeskalowana do [-1,1].
    Odporna na wartości skrajne — spadek do poziomu losowego nie zjada całej skali."""
    r = g.delta.rank(method="average", pct=True).to_numpy()
    return 2.0 * r - 1.0


def r_sign(g: pd.DataFrame) -> np.ndarray:
    """Najprostsza możliwa: poprawiło / nie poprawiło."""
    return np.where(g.delta > 0, 1.0, -1.0)


def r_relative_gain(g: pd.DataFrame) -> np.ndarray:
    """Przyrost względem bieżącego rekordu, symetrycznie obcięty."""
    base = np.maximum(g.best_before, 1e-6)
    return np.clip(g.delta / base, -1.0, 1.0)


def r_tanh_delta(g: pd.DataFrame) -> np.ndarray:
    """Płynne nasycenie zamiast twardego obcięcia — zachowuje uporządkowanie skrajnych."""
    s = max(float(g.current.std()), 1e-3)
    return np.tanh(g.delta / s)


CANDIDATES = {
    "headroom (obecna)": r_headroom,
    "skala symetryczna": r_symmetric_scale,
    "ranga przyrostu": r_delta_rank,
    "znak przyrostu": r_sign,
    "przyrost względny": r_relative_gain,
    "tanh przyrostu": r_tanh_delta,
}


def eta_squared_within(df: pd.DataFrame, col: str) -> float:
    """Ile wariancji nagrody tłumaczy strategia, licząc wewnątrz każdego zbioru."""
    between, total = 0.0, 0.0
    for _, g in df.groupby("dataset"):
        if len(g) < 4:
            continue
        mean = g[col].mean()
        total += ((g[col] - mean) ** 2).sum()
        for _, h in g.groupby("strategy"):
            between += len(h) * (h[col].mean() - mean) ** 2
    return float(between / total) if total > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="results/controller_study/20260829_001705")
    args = ap.parse_args()

    df = load_records(Path(args.run))
    if df.empty:
        sys.exit("Brak zapisanych nagród w tym przebiegu.")
    df["delta"] = df.current - df.best_before
    print(f"iteracji z metrykami: {len(df)}   zbiorów: {df.dataset.nunique()}   "
          f"strategii: {df.strategy.nunique()}")

    rng = np.random.RandomState(0)
    rows = []
    for name, fn in CANDIDATES.items():
        df[name] = np.concatenate([fn(g) for _, g in df.groupby(["dataset", "seed"], sort=False)])
        signal = eta_squared_within(df, name)
        # poziom odniesienia: te same nagrody, przetasowane etykiety strategii
        base = []
        shuffled = df.copy()
        for _ in range(N_PERMUTATIONS):
            shuffled["strategy"] = rng.permutation(df.strategy.values)
            base.append(eta_squared_within(shuffled, name))
        baseline = float(np.mean(base))
        v = df[name].to_numpy()
        rows.append({"nagroda": name, "eta2": signal, "poziom_losowy": baseline,
                     "iloraz": signal / baseline if baseline else np.nan,
                     "dodatnich_%": 100.0 * (v > 0).mean(),
                     "zakres": f"[{v.min():+.2f}, {v.max():+.2f}]"})

    out = pd.DataFrame(rows).sort_values("iloraz", ascending=False)
    print(f"\n{'nagroda':22}{'eta2':>8}{'losowy':>9}{'iloraz':>9}{'dodatnich':>11}  zakres")
    for _, r in out.iterrows():
        print(f"{r.nagroda:22}{r.eta2:8.4f}{r.poziom_losowy:9.4f}{r.iloraz:9.2f}"
              f"{r['dodatnich_%']:10.0f}%  {r.zakres}")
    path = RESULTS_DIR / "reward_design.csv"
    out.to_csv(path, index=False)
    print(f"\nZapisano: {path}")


if __name__ == "__main__":
    main()

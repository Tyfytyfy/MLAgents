"""
Ślad jednego przebiegu modelu zastępczego po znanej powierzchni odpowiedzi.

Siatka z analysis/action_space_signal.py zawiera wynik KAŻDEJ z 480 specyfikacji,
więc można pokazać krok po kroku, co las losowy wybiera i dlaczego: jakie ma
przewidywanie, jaką niepewność i co faktycznie dostaje.

Domyślnie pokazuje przebieg MEDIANOWY spośród --seeds uruchomień — żeby przykład
w dokumentacji nie był ani najlepszym, ani najgorszym przypadkiem.

Wynik trafia do docs/archiwum/architektura_model_zastepczy.md § 7.

Użycie:
    python -m analysis.surrogate_trace
    python -m analysis.surrogate_trace --dataset steel-plates-fault --budget 40
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlagents.paths import RESULTS_DIR

POLA = ["scaler", "selector", "sampler", "model"]
START_LOSOWY = 5
KAPPA = 1.0


def przebieg(X, y, seed, budzet):
    """Zwraca (najlepszy_wynik, indeksy_w_kolejnosci, slad_decyzji)."""
    rng = np.random.RandomState(seed)
    idx = list(rng.choice(len(y), size=min(START_LOSOWY, budzet), replace=False))
    slad = []
    for krok in range(len(idx), budzet):
        reszta = [i for i in range(len(y)) if i not in idx]
        if not reszta:
            break
        las = RandomForestRegressor(n_estimators=60, random_state=0, n_jobs=1)
        las.fit(X[idx], y[idx])
        drzewa = np.stack([d.predict(X[reszta]) for d in las.estimators_])
        przew, niep = drzewa.mean(0), drzewa.std(0)
        j = int(np.argmax(przew + KAPPA * niep))
        idx.append(reszta[j])
        slad.append((krok + 1, reszta[j], float(przew[j]), float(niep[j])))
    return float(y[idx].max()), idx, slad


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="cmc")
    ap.add_argument("--budget", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=60, help="ile przebiegów dla rozkładu")
    args = ap.parse_args()

    tab = pd.read_csv(RESULTS_DIR / "action_space_signal.csv")
    tab = tab[tab.dataset == args.dataset].dropna(subset=["accuracy"]).reset_index(drop=True)
    if tab.empty:
        sys.exit(f"Brak zbioru {args.dataset} w siatce.")

    kody = {p: {v: i for i, v in enumerate(sorted(tab[p].unique()))} for p in POLA}
    X = np.array([[kody[p][r[p]] for p in POLA] for _, r in tab.iterrows()], float)
    y = tab.accuracy.to_numpy()
    opt = y.max()

    # rozkład po seedach — kontekst dla pojedynczego śladu
    koncowe = np.array([przebieg(X, y, s, args.budget)[0] for s in range(args.seeds)])
    mediana = float(np.median(koncowe))
    seed = int(np.argmin(np.abs(koncowe - mediana)))

    print(f"=== {args.dataset} ===")
    print(f"przestrzeń {len(tab)} specyfikacji, optimum {opt:.4f}, budżet {args.budget} "
          f"({100*args.budget/len(tab):.1f}% przestrzeni)")
    print(f"\n{args.seeds} przebiegów: mediana {mediana:.4f}  średnia {koncowe.mean():.4f}  "
          f"min {koncowe.min():.4f}  maks {koncowe.max():.4f}")
    print(f"przebieg medianowy: seed {seed}\n")

    _, idx, slad = przebieg(X, y, seed, args.budget)
    print(f"{'krok':>4} {'scaler':9} {'selector':10} {'sampler':14} {'model':13} "
          f"{'przew.':>7} {'niep.':>6} {'wynik':>7} {'rekord':>7}")
    hist = idx[:START_LOSOWY]
    for i in hist:
        r = tab.iloc[i]
        print(f"{'los':>4} {r.scaler:9} {r.selector:10} {r.sampler:14} {r.model:13} "
              f"{'—':>7} {'—':>6} {y[i]:7.4f} {y[hist].max():7.4f}")
    hist = list(hist)
    for krok, i, przew, niep in slad:
        hist.append(i)
        r = tab.iloc[i]
        print(f"{krok:4d} {r.scaler:9} {r.selector:10} {r.sampler:14} {r.model:13} "
              f"{przew:7.4f} {niep:6.4f} {y[i]:7.4f} {y[hist].max():7.4f}")
    print(f"\nkoniec: {y[hist].max():.4f}   luka do optimum {y[hist].max()-opt:+.4f}")


if __name__ == "__main__":
    main()

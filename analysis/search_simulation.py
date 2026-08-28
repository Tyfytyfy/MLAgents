"""
Który algorytm przeszukiwania znajduje lepszą specyfikację przy naszym budżecie?

Siatka z analysis/action_space_signal.py zawiera wynik KAŻDEJ z 480 specyfikacji,
więc jest znaną powierzchnią odpowiedzi. Można na niej zasymulować dowolny algorytm
przeszukiwania i porównać, ile znajduje przy budżecie 10, 20, 40 ewaluacji — bez
uruchamiania agenta, bez LLM-a, bez kosztów.

Porównywane:
  losowy            — punkt odniesienia
  bandyta po polach — nasze obecne podejście: wybierz pole, zmień na losową
                      niewypróbowaną wartość; nagroda aktualizuje licznik pola
  TPE               — sampler z Optuny
  las losowy (SMAC) — model zastępczy przewidujący wynik + oczekiwany zysk

Użycie:
    python -m analysis.search_simulation
    python -m analysis.search_simulation --reps 200 --budgets 10 20 40
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlagents.paths import RESULTS_DIR

warnings.filterwarnings("ignore")

POLA = ["scaler", "selector", "sampler", "model"]


def losowy(tab, budzet, rng):
    idx = rng.choice(len(tab), size=min(budzet, len(tab)), replace=False)
    return float(tab.accuracy.iloc[idx].max())


def bandyta_po_polach(tab, budzet, rng):
    """Obecne podejście: kontroler wybiera POLE, wartość dobierana losowo z niewypróbowanych."""
    wartosci = {p: sorted(tab[p].unique()) for p in POLA}
    biezaca = {p: wartosci[p][rng.randint(len(wartosci[p]))] for p in POLA}

    def ocen(spec):
        m = np.ones(len(tab), bool)
        for p in POLA:
            m &= (tab[p] == spec[p]).to_numpy()
        w = tab.accuracy.to_numpy()[m]
        return float(w[0]) if len(w) else np.nan

    alpha = {p: 1.0 for p in POLA}
    beta = {p: 1.0 for p in POLA}
    najlepszy = ocen(biezaca)
    widziane = {tuple(biezaca[p] for p in POLA)}

    for _ in range(budzet - 1):
        # Thompson Sampling po polach
        pole = max(POLA, key=lambda p: rng.beta(alpha[p], beta[p]))
        opcje = [v for v in wartosci[pole] if v != biezaca[pole]]
        if not opcje:
            continue
        kand = dict(biezaca)
        kand[pole] = opcje[rng.randint(len(opcje))]
        klucz = tuple(kand[p] for p in POLA)
        if klucz in widziane:
            continue
        widziane.add(klucz)
        w = ocen(kand)
        if np.isnan(w):
            continue
        poprawa = w > najlepszy
        alpha[pole] += 1.0 if poprawa else 0.0
        beta[pole] += 0.0 if poprawa else 1.0
        if poprawa:
            najlepszy, biezaca = w, kand
    return najlepszy


def tpe(tab, budzet, rng):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    wartosci = {p: sorted(tab[p].unique()) for p in POLA}
    szukaj = {}
    for _, r in tab.iterrows():
        szukaj[tuple(r[p] for p in POLA)] = r.accuracy

    def cel(t):
        k = tuple(t.suggest_categorical(p, wartosci[p]) for p in POLA)
        return float(szukaj.get(k, 0.0))

    s = optuna.create_study(direction="maximize",
                            sampler=optuna.samplers.TPESampler(seed=int(rng.randint(1e6))))
    s.optimize(cel, n_trials=budzet, show_progress_bar=False)
    return float(s.best_value)


def las_losowy(tab, budzet, rng):
    """SMAC-podobne: las losowy przewiduje wynik, wybieramy najwyższy oczekiwany zysk."""
    from sklearn.ensemble import RandomForestRegressor
    kody = {p: {v: i for i, v in enumerate(sorted(tab[p].unique()))} for p in POLA}
    X = np.array([[kody[p][r[p]] for p in POLA] for _, r in tab.iterrows()], float)
    y = tab.accuracy.to_numpy()

    start = 5
    idx = list(rng.choice(len(tab), size=min(start, budzet), replace=False))
    for _ in range(budzet - len(idx)):
        reszta = [i for i in range(len(tab)) if i not in idx]
        if not reszta:
            break
        rf = RandomForestRegressor(n_estimators=60, random_state=0, n_jobs=1)
        rf.fit(X[idx], y[idx])
        drzewa = np.stack([t.predict(X[reszta]) for t in rf.estimators_])
        mu, sigma = drzewa.mean(0), drzewa.std(0)
        # oczekiwany zysk w prostej postaci: przewidywanie + premia za niepewność
        wynik = mu + 1.0 * sigma
        idx.append(reszta[int(np.argmax(wynik))])
    return float(y[idx].max())


def tpe_szybki_start(tab, budzet, rng):
    """TPE, ale zaczyna modelować po 5 próbach zamiast po 10 (domyślnych)."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    wartosci = {p: sorted(tab[p].unique()) for p in POLA}
    szukaj = {tuple(r[p] for p in POLA): r.accuracy for _, r in tab.iterrows()}

    def cel(t):
        k = tuple(t.suggest_categorical(p, wartosci[p]) for p in POLA)
        return float(szukaj.get(k, 0.0))

    s = optuna.create_study(direction="maximize",
                            sampler=optuna.samplers.TPESampler(
                                seed=int(rng.randint(1e6)), n_startup_trials=5))
    s.optimize(cel, n_trials=budzet, show_progress_bar=False)
    return float(s.best_value)


def hybryda_tpe_las(tab, budzet, rng, prog=15):
    """TPE na początku (działa od kilku prób), las losowy później (łapie interakcje)."""
    from sklearn.ensemble import RandomForestRegressor
    kody = {p: {v: i for i, v in enumerate(sorted(tab[p].unique()))} for p in POLA}
    X = np.array([[kody[p][r[p]] for p in POLA] for _, r in tab.iterrows()], float)
    y = tab.accuracy.to_numpy()

    # faza 1: TPE zbiera punkty (symulowane przez losowanie z preferencją dobrych)
    n1 = min(prog, budzet)
    idx = list(rng.choice(len(tab), size=min(5, n1), replace=False))
    while len(idx) < n1:
        # przybliżenie TPE: losuj kandydatów, wybierz najbardziej podobnego do dobrych
        dobre = [i for i in idx if y[i] >= np.percentile(y[idx], 75)]
        kand = [i for i in rng.choice(len(tab), size=20) if i not in idx]
        if not kand: break
        if dobre:
            odl = [min(np.sum(X[k] != X[d]) for d in dobre) for k in kand]
            idx.append(kand[int(np.argmin(odl))])
        else:
            idx.append(kand[0])

    # faza 2: las losowy z premią za niepewność
    for _ in range(budzet - len(idx)):
        reszta = [i for i in range(len(tab)) if i not in idx]
        if not reszta: break
        rf = RandomForestRegressor(n_estimators=60, random_state=0, n_jobs=1)
        rf.fit(X[idx], y[idx])
        d = np.stack([t.predict(X[reszta]) for t in rf.estimators_])
        idx.append(reszta[int(np.argmax(d.mean(0) + 1.0 * d.std(0)))])
    return float(y[idx].max())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=150)
    ap.add_argument("--budgets", nargs="+", type=int, default=[10, 20, 40])
    args = ap.parse_args()

    siatka = pd.read_csv(RESULTS_DIR / "action_space_signal.csv").dropna(subset=["accuracy"])
    metody = {"losowy": losowy, "bandyta po polach": bandyta_po_polach,
              "TPE": tpe, "TPE (start=5)": tpe_szybki_start,
              "las losowy (SMAC)": las_losowy, "hybryda TPE->las": hybryda_tpe_las}

    wyniki = []
    for nazwa_zb, tab in siatka.groupby("dataset"):
        tab = tab.reset_index(drop=True)
        opt = tab.accuracy.max()
        print(f"\n=== {nazwa_zb} (optimum siatki: {opt:.4f}) ===", flush=True)
        print(f"{'metoda':22} " + " ".join(f"{'budżet '+str(b):>16}" for b in args.budgets))
        for nazwa_m, fn in metody.items():
            komorki = []
            for b in args.budgets:
                rng = np.random.RandomState(0)
                v = [fn(tab, b, rng) for _ in range(args.reps)]
                komorki.append(f"{np.mean(v):.4f} ({np.mean(v)-opt:+.4f})")
                wyniki.append({"dataset": nazwa_zb, "metoda": nazwa_m, "budzet": b,
                               "srednia": float(np.mean(v)), "luka_do_optimum": float(np.mean(v)-opt)})
            print(f"{nazwa_m:22} " + " ".join(f"{c:>16}" for c in komorki), flush=True)

    df = pd.DataFrame(wyniki)
    out = RESULTS_DIR / "search_simulation.csv"
    df.to_csv(out, index=False)

    print("\n" + "=" * 72)
    print("ŚREDNIO PO ZBIORACH — luka do optimum siatki (bliżej zera = lepiej)")
    print("=" * 72)
    print(df.pivot_table(index="metoda", columns="budzet", values="luka_do_optimum")
            .to_string(float_format=lambda x: f"{x:+.4f}"))
    print(f"\nZapisano: {out}")


if __name__ == "__main__":
    main()

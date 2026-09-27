"""Ile ziaren i ile zbiorow potrzeba, zeby badanie porownawcze cos rozstrzygnelo.

Powod: plan_porownania.md rozdz. 6 zapisuje kryterium sukcesu "nasz system > TPE o >= 0,01
w metryce natywnej, p < 0,05" przy 12 zbiorach x 3 ziarna. Na przebiegach z 26-27.09 wyszlo,
ze rozrzut miedzy ziarnami na vehicle (0,02-0,03) jest WIEKSZY od mierzonego efektu, wiec
kryterium moze byc nieosiagalne w zaplanowanym rozmiarze. Ten skrypt to sprawdza, zanim
wydamy 7-12 dni CPU na wynik nierozstrzygajacy.

Model: test sparowany po ZBIORACH. Dla zbioru d liczymy roznice srednich po ziarnach
    Delta_d = mean_s(nowa) - mean_s(stara),
o wariancji  Var(Delta_d) = tau_het^2 + 2 sigma_seed^2 / n_seeds,
gdzie tau_het to niejednorodnosc PRAWDZIWEGO efektu miedzy zbiorami (efekt nie musi byc
wszedzie taki sam), a sigma_seed to rozrzut miedzy ziarnami w obrebie zbioru i konfiguracji.
Test po D zbiorach ma SE = sd(Delta_d)/sqrt(D), wiec wymagana liczba zbiorow to

    D >= ( (z_{1-alpha/2} + z_{moc}) * sd(Delta_d) / delta )^2.

sigma_seed szacujemy z dziennikow. UWAGA: grupy o sd dokladnie 0,0000 to przebiegi, w ktorych
zaden ziarno nic nie poprawilo - to nie "maly szum", tylko brak zdarzenia, wiec licza sie
osobno.

Uzycie: python -m analysis.power_design
"""

import collections
import glob
import json

import numpy as np
from scipy.stats import norm

ALPHA = 0.05
POWER = 0.80
DELTY = [0.005, 0.010, 0.020]
ZIARNA = [3, 5, 10]
HETEROGENICZNOSC = [0.000, 0.010]      # tau_het: 0 = efekt identyczny na kazdym zbiorze


def sigma_seed_z_dziennikow():
    grupy = collections.defaultdict(dict)
    for f in glob.glob("results/controller_study/2026*/runs*.jsonl"):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r.get("status") != "success":
                continue
            v = r.get("report_mean") if r.get("report_mean") is not None else r.get("best_value")
            if v is None:
                continue
            grupy[(r.get("dataset"), r.get("arm"))][r.get("seed")] = float(v)
    zerowe, niezerowe = [], []
    for klucz, d in grupy.items():
        if len(d) < 2:
            continue
        sd = float(np.std(list(d.values()), ddof=1))
        (zerowe if sd < 1e-9 else niezerowe).append((klucz, sd, len(d)))
    return zerowe, niezerowe


def wymagane_D(delta, sd_delta):
    z = norm.ppf(1 - ALPHA / 2) + norm.ppf(POWER)
    return (z * sd_delta / delta) ** 2


def main():
    zerowe, niezerowe = sigma_seed_z_dziennikow()
    sds = np.array([x[1] for x in niezerowe])
    print(f"Grupy (zbior, ramie) z >= 2 ziarnami: {len(zerowe) + len(niezerowe)}")
    print(f"  o rozrzucie DOKLADNIE zero: {len(zerowe)} — to przebiegi, w ktorych zaden ziarno")
    print(f"    nic nie poprawilo, wiec nie sa dowodem niskiego szumu:")
    for (ds, arm), _, n in sorted(zerowe):
        print(f"      {ds:<26}{arm:<18} n={n}")
    print(f"  o rozrzucie dodatnim: {len(niezerowe)}")
    for (ds, arm), sd, n in sorted(niezerowe, key=lambda x: -x[1]):
        print(f"      {ds:<26}{arm:<18} n={n}  sd={sd:.4f}")
    if not len(sds):
        return
    kandydaci = {"mediana": float(np.median(sds)),
                 "srednia": float(np.mean(sds)),
                 "75. centyl": float(np.percentile(sds, 75)),
                 "najgorszy": float(sds.max())}
    print("\nsigma_seed do rachunku:", ", ".join(f"{k} {v:.4f}" for k, v in kandydaci.items()))

    print(f"\n=== Wymagana liczba ZBIOROW przy mocy {POWER:.0%}, alpha {ALPHA}")
    print("(test sparowany po zbiorach; 'niejedn.' = rozrzut prawdziwego efektu miedzy zbiorami)")
    for nazwa, sigma in kandydaci.items():
        print(f"\n  sigma_seed = {sigma:.4f}  ({nazwa})")
        print(f"    {'niejedn.':>9}{'ziaren':>8}" + "".join(f"{f'D dla {d:.3f}':>14}" for d in DELTY))
        for het in HETEROGENICZNOSC:
            for ns in ZIARNA:
                sd_delta = float(np.sqrt(het ** 2 + 2 * sigma ** 2 / ns))
                wiersz = "".join(f"{wymagane_D(d, sd_delta):>14.1f}" for d in DELTY)
                print(f"    {het:>9.3f}{ns:>8}{wiersz}")

    # To jest liczba, ktora naprawdę decyduje: kryterium z planu jest zapisane NA GRUPIE Z,
    # czyli na 6 zbiorach, nie na 12. Test na 6 zbiorach jest slabszy o czynnik sqrt(2).
    print("\n=== Co da sie wykryc na GRUPIE Z (6 zbiorow) - to jest test z kryterium")
    print(f"    {'sigma_seed':>11}{'niejedn.':>9}{'ziaren':>8}{'dwustronny':>12}{'jednostronny':>14}")
    z2 = norm.ppf(1 - ALPHA / 2) + norm.ppf(POWER)
    z1 = norm.ppf(1 - ALPHA) + norm.ppf(POWER)
    for nazwa, sigma in kandydaci.items():
        for het in HETEROGENICZNOSC:
            for ns in ZIARNA:
                sd_delta = float(np.sqrt(het ** 2 + 2 * sigma ** 2 / ns))
                d2 = z2 * sd_delta / np.sqrt(6)
                d1 = z1 * sd_delta / np.sqrt(6)
                znak = "  <- spelnia" if d1 <= 0.010 else ""
                print(f"    {sigma:>11.4f}{het:>9.3f}{ns:>8}{d2:>12.4f}{d1:>14.4f}{znak}")

    print("\n=== Odwrotnie: co da sie wykryc przy 12 zbiorach")
    z = norm.ppf(1 - ALPHA / 2) + norm.ppf(POWER)
    print(f"    {'sigma_seed':>11}{'niejedn.':>9}{'ziaren':>8}{'delta wykrywalna':>19}")
    for nazwa, sigma in kandydaci.items():
        for het in HETEROGENICZNOSC:
            for ns in ZIARNA:
                sd_delta = float(np.sqrt(het ** 2 + 2 * sigma ** 2 / ns))
                delta_min = z * sd_delta / np.sqrt(12)
                print(f"    {sigma:>11.4f}{het:>9.3f}{ns:>8}{delta_min:>19.4f}")

    print("\nKryterium z plan_porownania.md rozdz. 6: delta >= 0,010 przy p < 0,05.")


if __name__ == "__main__":
    main()

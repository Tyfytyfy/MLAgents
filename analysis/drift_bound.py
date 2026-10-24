"""Granica na E[tau] z dryfu multiplikatywnego - gdzie przestaje byc pusta?

Dowody zbieznosci sa w docs/czytaj/11_zbieznosc_do_sprawdzenia.md: Twierdzenie 1
(bezwarunkowo) i Twierdzenie 2 (warunkowo na (A2), postac addytywna). Problemem nie jest
brak dowodu, a to, ze granica jest LICZBOWO PUSTA przy T = 25. Ten skrypt odpowiada na
jedno pytanie: przy jakich parametrach granica zaczyna cokolwiek mowic.

Dryf multiplikatywny (Doerr, Johannsen, Winzen 2012): jesli dla kazdej historii
    E[e_{t+1} | H_t] <= (1 - delta) * e_t,
to    E[tau(e_min)] <= (1 + ln(e_0 / e_min)) / delta.

Postac addytywna daje m = ceil(e_0/Delta_min) w liczniku, czyli 40 przy Delta_min = 0,005.
Multiplikatywna daje ln(e_0/e_min), czyli ~1,4-3,7. To jest cala nadzieja na granice
niepusta - i dlatego liczymy ja osobno.

KLUCZOWE ZASTRZEZENIE, ktore decyduje o wyniku: delta musi byc ograniczone z dolu
JEDNOSTAJNIE po historiach. Nachylenie regresji przez zero (c = 0,0758 z drift_form.py)
jest SREDNIA zdominowana przez stany o duzym zapasie i NIE jest ograniczeniem dolnym.
Jednostajne delta to minimum po pasmach zapasu - a te roznia sie dziesieciokrotnie.

Dlatego raportujemy trzy rzeczy osobno:
  1. delta jednostajne (minimum po pasmach, z dolna granica ufnosci) -> granica uczciwa
  2. delta srednie pod rzeczywista polityka                          -> granica kalibrowana,
                                                                        nie gwarancja
  3. delta warunkowe na pasmie zapasu -> gdzie granica JEST niepusta przy T = 25

Uzycie: python -m analysis.drift_bound [--T 25] [--e-min 0.10]
"""

import argparse
import json
from pathlib import Path

import numpy as np

from analysis.drift_form import MARGINES, obserwacje, sufity

N_BOOT = 10000
ALFA = 0.05

# Zbiory o konflikcie etykiet >= 30%, zmierzonym w fazie I (docs/czytaj/10 punkt 2),
# NIEZALEZNIE i PRZED ta analiza. Na nich hipoteza (A2) nie moze zachodzic, bo nie ma
# czego wygrac - a nie dlatego, ze petla nie zbiega. Wylaczenie ich jest ograniczeniem
# ZAKRESU twierdzenia (spojnym z przeslanka (A4') o zapasie), nie filtrem post hoc;
# ale trzeba to deklarowac jawnie, bo recenzent ma prawo to zakwestionowac.
KONFLIKT_ETYKIET = {"cmc": 0.32, "mfeat-morphological": 0.48, "dresses-sales": 0.50}


def c_z_granica(zapas, poprawa, rng):
    """Iloraz E[poprawa]/E[zapas] plus dolna granica ufnosci z bootstrapu po iteracjach."""
    if len(zapas) < 5:
        return float("nan"), float("nan")
    punkt = float(poprawa.mean() / zapas.mean())
    idx = rng.integers(0, len(zapas), size=(N_BOOT, len(zapas)))
    boot = poprawa[idx].mean(axis=1) / zapas[idx].mean(axis=1)
    return punkt, float(np.quantile(boot, ALFA))


def granica(e_0, e_min, delta):
    """(1 + ln(e_0/e_min)) / delta; nan gdy delta <= 0."""
    if not (delta > 0) or e_min >= e_0:
        return float("nan")
    return (1.0 + np.log(e_0 / e_min)) / delta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=25, help="budzet iteracji")
    ap.add_argument("--e-min", type=float, default=0.10, help="docelowy zapas resztkowy")
    ap.add_argument("--e-0", type=float, default=0.20, help="zapas poczatkowy")
    ap.add_argument("--kubelki", type=int, default=6)
    ap.add_argument("--przesiew", action="store_true",
                    help="wylacz zbiory o konflikcie etykiet >= 30% (KONFLIKT_ETYKIET)")
    ap.add_argument("--out", default="results/drift_bound.json")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    suf = sufity()
    obs = obserwacje()
    naj = {}
    for ds, rek, popr in obs:
        naj[ds] = max(naj.get(ds, 0.0), rek + popr)
    dane = []
    odrzucone = 0
    for ds, rek, popr in obs:
        if args.przesiew and ds.replace("_anon", "") in KONFLIKT_ETYKIET:
            odrzucone += 1
            continue
        y_max = max(suf.get(ds, 0.0), naj.get(ds, 0.0) + MARGINES)
        h = y_max - rek
        if h > 1e-6:
            dane.append((h, popr))
    if args.przesiew:
        print(f"przesiew: odrzucone {odrzucone} iteracji ze zbiorow "
              f"{sorted(KONFLIKT_ETYKIET)}")
    h = np.array([d[0] for d in dane])
    a = np.array([d[1] for d in dane])
    print(f"{len(dane)} iteracji z dodatnim zapasem; e_0 = {args.e_0}, "
          f"e_min = {args.e_min}, T = {args.T}")
    print(f"licznik granicy: 1 + ln(e_0/e_min) = {1 + np.log(args.e_0 / args.e_min):.3f}")

    # --- 3. delta warunkowe na pasmie zapasu -------------------------------------------
    prog = np.quantile(h, np.linspace(0, 1, args.kubelki + 1))
    print(f"\n=== czas PRZEJSCIA przez pasmo: (1 + ln(hi/lo)) / delta_pasma")
    print(f"{'pasmo zapasu':>20}{'n':>6}{'delta':>9}{'LCB':>9}{'1+ln(hi/lo)':>13}"
          f"{'przejscie':>11}{'LCB':>10}{'<=T?':>6}")
    pasma = []
    suma_pkt = suma_lcb = 0.0
    for i in range(args.kubelki):
        lo, hi = prog[i], prog[i + 1]
        m = (h >= lo) & (h <= hi if i == args.kubelki - 1 else h < hi)
        c, c_lcb = c_z_granica(h[m], a[m], rng)
        licznik = 1.0 + np.log(hi / lo) if lo > 0 else float("nan")
        t_pkt = licznik / c if c > 0 else float("inf")
        t_lcb = licznik / c_lcb if c_lcb > 0 else float("inf")
        suma_pkt += t_pkt
        suma_lcb += t_lcb
        ok = "TAK" if t_lcb <= args.T else "nie"
        print(f"{f'{lo:.3f}-{hi:.3f}':>20}{int(m.sum()):>6}{c:>9.4f}{c_lcb:>9.4f}"
              f"{licznik:>13.3f}{t_pkt:>11.1f}{t_lcb:>10.1f}{ok:>6}")
        pasma.append({"pasmo": f"{lo:.3f}-{hi:.3f}", "n": int(m.sum()),
                      "delta": round(c, 5), "delta_lcb": round(c_lcb, 5),
                      "licznik": round(float(licznik), 4),
                      "przejscie": round(t_pkt, 1), "przejscie_lcb": round(t_lcb, 1),
                      "niepusta": bool(t_lcb <= args.T)})
    print(f"{'SUMA (zejscie przez wszystkie pasma)':>59}{suma_pkt:>11.1f}{suma_lcb:>10.1f}")
    wynik_lancuch = {"suma_pkt": round(suma_pkt, 1), "suma_lcb": round(suma_lcb, 1)}

    # --- 1. delta jednostajne: minimum po pasmach ---------------------------------------
    lcb = [p["delta_lcb"] for p in pasma if p["delta_lcb"] == p["delta_lcb"]]
    pkt = [p["delta"] for p in pasma if p["delta"] == p["delta"]]
    d_jedn, d_jedn_lcb = min(pkt), min(lcb)
    g_jedn, g_jedn_lcb = (granica(args.e_0, args.e_min, d_jedn),
                          granica(args.e_0, args.e_min, d_jedn_lcb))
    print(f"\n=== 1. GWARANCJA (delta jednostajne = minimum po pasmach)")
    print(f"  delta = {d_jedn:.4f} (punktowo), {d_jedn_lcb:.4f} (dolna granica ufnosci)")
    print(f"  E[tau] <= {g_jedn:.0f} punktowo, {g_jedn_lcb:.0f} z LCB")
    print(f"  wobec budzetu T = {args.T}: {'NIEPUSTA' if g_jedn_lcb <= args.T else 'PUSTA'}"
          f"  (iloraz {g_jedn_lcb / args.T:.0f}x)")

    # --- 2. delta srednie pod rzeczywista polityka --------------------------------------
    c_pol, c_pol_lcb = c_z_granica(h, a, rng)
    g_pol, g_pol_lcb = (granica(args.e_0, args.e_min, c_pol),
                        granica(args.e_0, args.e_min, c_pol_lcb))
    print(f"\n=== 2. KALIBRACJA (delta srednie pod rzeczywista polityka - NIE gwarancja)")
    print(f"  delta = {c_pol:.4f} (punktowo), {c_pol_lcb:.4f} (LCB)")
    print(f"  E[tau] <= {g_pol:.1f} punktowo, {g_pol_lcb:.1f} z LCB")
    print(f"  wobec T = {args.T}: {'NIEPUSTA' if g_pol_lcb <= args.T else 'PUSTA'}")

    # --- jaki budzet bylby potrzebny -----------------------------------------------------
    print(f"\n=== jaki T byłby potrzebny, zeby gwarancja z pkt 1 byla niepusta")
    print(f"  przy e_min = {args.e_min}: T >= {g_jedn_lcb:.0f}")
    for em in (0.15, 0.12, 0.10, 0.05):
        if em < args.e_0:
            print(f"    e_min = {em:.2f}: T >= {granica(args.e_0, em, d_jedn_lcb):.0f}")

    wynik = {"n": len(dane), "e_0": args.e_0, "e_min": args.e_min, "T": args.T,
             "licznik": round(float(1 + np.log(args.e_0 / args.e_min)), 4),
             "pasma": pasma, "lancuch": wynik_lancuch,
             "gwarancja": {"delta": round(d_jedn, 5), "delta_lcb": round(d_jedn_lcb, 5),
                           "granica": round(g_jedn, 1), "granica_lcb": round(g_jedn_lcb, 1),
                           "niepusta": bool(g_jedn_lcb <= args.T)},
             "kalibracja": {"delta": round(c_pol, 5), "delta_lcb": round(c_pol_lcb, 5),
                            "granica": round(g_pol, 2), "granica_lcb": round(g_pol_lcb, 2),
                            "niepusta": bool(g_pol_lcb <= args.T)}}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(wynik, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"\nzapisane: {out}")


if __name__ == "__main__":
    main()

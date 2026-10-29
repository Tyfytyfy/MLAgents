"""Liczby do docs/czytaj/15_program_eksperymentow.md - rozmiary prob i budzet.

Zalozenia o czasie (jawne, do korekty po pilotazu):
  - stary szacunek: 12-20 dni CPU na 180 przebiegow po 25 iteracji
    => 3,8-6,4 min na iteracje na jeden proces roboczy
  - wykonanie w eksperymencie B (jedno zamowienie z zamrozonego stanu) kosztuje tyle co
    jedna iteracja; przy r powtorzonych ocenach koszt oceny rosnie r-krotnie, ale
    przyjmujemy ostroznie koszt calej iteracji razy r

Rozmiar ramienia w eksperymencie A: 1050-1580 iteracji (dok. 11 rozdz. 12, q losowego
~0,060, efekt projektu x2-3).

Uzycie: python -m analysis.experiment_plan_numbers
"""

from math import sqrt

from scipy import stats

MIN_NA_ITER = (3.84, 6.40)
RAMIE = (1050, 1580)
K = 9


def wilson_dolna(p_hat, n, alfa):
    z = stats.norm.ppf(1 - alfa)
    mian = 1 + z * z / n
    srodek = p_hat + z * z / (2 * n)
    pol = z * sqrt(p_hat * (1 - p_hat) / n + z * z / (4 * n * n))
    return (srodek - pol) / mian


def main():
    print("=== B: dolna granica Wilsona na komorke (stan x akcja), R powtorzen")
    print("    jednostronnie alfa = 0,05 oraz z Bonferronim po S*K = 90 komorkach")
    print(f"{'p^':>6}{'R':>6}{'LB alfa=0,05':>14}{'LB alfa/90':>12}")
    for p in (0.1, 0.2, 0.3):
        for R in (20, 50, 100, 200):
            print(f"{p:>6.2f}{R:>6}{wilson_dolna(p, R, 0.05):>14.3f}"
                  f"{wilson_dolna(p, R, 0.05 / 90):>12.3f}")
    print("\n    to samo dla zgodnosci eps:")
    for e in (0.6, 0.8):
        for R in (20, 50, 100):
            print(f"{e:>6.2f}{R:>6}{wilson_dolna(e, R, 0.05):>14.3f}"
                  f"{wilson_dolna(e, R, 0.05 / 90):>12.3f}")

    print("\n=== budzet w iteracjach (wykonaniach)")
    eks = [
        ("A' przemiatanie eta: 0; 0,05; 0,1; 0,2; 0,5; 1", 6 * RAMIE[0], 6 * RAMIE[1]),
        ("B  powtorki: 10 stanow x 9 akcji x 50 powt. x r=2", 10 * 9 * 50 * 2, 10 * 9 * 50 * 2),
        ("E  drabina wykonawcow: 4 modele x (1000 it. + 540 powt.)", 4 * 1540, 4 * 1540),
        ("F  Thompson kontekstowy: 1 dodatkowe ramie", RAMIE[0], RAMIE[1]),
        ("G  dlugi horyzont T=100: 2 ramiona x 20 przebiegow", 2 * 20 * 100, 2 * 20 * 100),
        ("art. badanie porownawcze: 180 przebiegow x 25", 180 * 25, 180 * 25),
    ]
    lo_sum = hi_sum = 0
    print(f"{'eksperyment':<58}{'iteracje':>16}")
    for nazwa, lo, hi in eks:
        lo_sum += lo; hi_sum += hi
        print(f"{nazwa:<58}{(f'{lo}' if lo == hi else f'{lo}-{hi}'):>16}")
    print(f"{'RAZEM':<58}{f'{lo_sum}-{hi_sum}':>16}")

    print("\n=== czas kazdego badania osobno przy 32 procesach (godziny zegarowe)")
    osobno = [("pilotaz: 4 wykonawcow x 2 zbiory x 2 ziarna x 25", 400, 400)] + eks
    for nazwa, lo, hi in osobno:
        h_lo = lo * MIN_NA_ITER[0] / 60 / 32
        h_hi = hi * MIN_NA_ITER[1] / 60 / 32
        print(f"  {nazwa:<58}{h_lo:>6.1f}-{h_hi:<6.1f} h")

    czesci = {"CZESC I  zbieznosc (pilotaz, A', B, G)": ("pilotaz", "A'", "B ", "G "),
              "CZESC II kolejne badania (E, F, porownawcze)": ("E ", "F ", "art.")}
    for etyk, przedrostki in czesci.items():
        lo = sum(a for n, a, _ in osobno if n.startswith(przedrostki))
        hi = sum(b for n, _, b in osobno if n.startswith(przedrostki))
        print(f"  {etyk:<58}{lo:>6}-{hi:<6} iter.  "
              f"{lo * MIN_NA_ITER[0] / 60 / 32:.1f}-{hi * MIN_NA_ITER[1] / 60 / 32:.1f} h przy 32 proc.")

    wh_lo = lo_sum * MIN_NA_ITER[0] / 60
    wh_hi = hi_sum * MIN_NA_ITER[1] / 60
    print(f"\n=== czas: {wh_lo:.0f}-{wh_hi:.0f} godzin-procesow")
    for w in (16, 32, 64):
        print(f"  przy {w:>2} procesach rownoleglych: {wh_lo / w / 24:.1f}-{wh_hi / w / 24:.1f} doby")


if __name__ == "__main__":
    main()

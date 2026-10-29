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


# Wykonawcy sprawdzeni 29.10.2026 w bibliotece Ollamy i na Hugging Face.
MODELE = [
    ("North Mini Code 1.0", "MoE 30B / 3B akt.", "kandydat na glowny; koder (Cohere)"),
    ("Devstral Small 2 24B", "gesty", "kandydat na glowny; koder (Mistral)"),
    ("Qwen3.8-27B", "gesty", "kandydat na glowny; ogolny, najnowszy Qwen"),
    ("Gemma 4 26B", "MoE 25,2B / 3,8B akt.", "drabina: ogolny, inna rodzina (Google)"),
    ("Qwen3.5-27B", "gesty", "drabina: generacja przy stalym rozmiarze"),
    ("Qwen3.5-9B", "gesty", "drabina: ogolny 9B; celowo slaby"),
    ("Ornith 9B", "nie podano", "drabina: koder 9B; specjalizacja przy malym rozmiarze"),
]
N_MOD = len(MODELE)
N_OCALALE = 5     # zalozenie: tyle modeli przechodzi stopien 1 przesiewu
N_K1 = 5          # drabina w wariancie B: top 3 z przesiewu + oba modele 9B


def plan_z_zapasem():
    """Wariant przy lokalnym wykonawcy (bez kosztu iteracji), modele do 30B."""
    print("\n" + "=" * 78 + "\nPLAN Z ZAPASEM (wykonawca lokalny)\n" + "=" * 78)

    # Z3 dwuetapowo: etap 1 wskazuje k*(s) i drugie miejsce, etap 2 mierzy tylko je na
    # SWIEZYCH probach, wiec Bonferroni obejmuje S*2 komorek zamiast S*K.
    S, R1, R2, r, TOP = 15, 30, 150, 2, 2
    print(f"\n=== Z3 dwuetapowo: S={S} stanow; etap 1: 9 akcji x {R1}; "
          f"etap 2: {TOP} najlepsze x {R2} swiezych; r={r}")
    print(f"{'':>8}{'jednoetap. R=50, /90':>22}{f'dwuetap. n={R2}, /{S * TOP}':>24}")
    for nazwa, v in (("p^=0,1", 0.1), ("p^=0,2", 0.2), ("p^=0,3", 0.3),
                     ("eps^=0,6", 0.6), ("eps^=0,8", 0.8)):
        print(f"{nazwa:>8}{wilson_dolna(v, 50, 0.05 / 90):>22.3f}"
              f"{wilson_dolna(v, R2, 0.05 / (S * TOP)):>24.3f}")
    z3_e1 = S * 9 * R1 * r
    z3_e2 = S * TOP * R2 * r
    print(f"  ocen: etap 1 {z3_e1}, etap 2 {z3_e2}; generacji kodu: {S * 9 * R1 + S * TOP * R2}")

    print(f"\n=== wykonawcy ({N_MOD}):")
    for nazwa, budowa, rola in MODELE:
        print(f"  {nazwa:<24}{budowa:<28}{rola}")
    plan = [
        (f"Z1a przesiew st. 1: {N_MOD} modeli x 2 zbiory x 1 ziarno x 25", "I", N_MOD * 2 * 1 * 25),
        (f"Z1b przesiew st. 2: {N_OCALALE} ocalalych x 3 zb. x 2 ziarna x 25", "I",
         N_OCALALE * 3 * 2 * 25),
        ("Z1c dobor ustawien: 2 najlepsze przy T=0,7 + North z rozumowaniem", "I",
         2 * 3 * 2 * 25 + 1 * 3 * 2 * 25),
        ("Z4 przemiatanie eta: 6 ramion x 8 zbiorow x 8 ziaren x 25", "I", 6 * 8 * 8 * 25),
        ("Z3 certyfikat dwuetapowy", "I", z3_e1 + z3_e2),
        ("Z6 dlugi horyzont: 3 ramiona (eta 0; 0,1; 1) x 5 zb. x 6 ziaren x 100", "I",
         3 * 5 * 6 * 100),
        (f"K1a typ kanalu: {N_K1} modeli x 2 temperatury x (3 stany x 9 x 20)", "II",
         N_K1 * 2 * 3 * 9 * 20),
        (f"K1b dychotomia: {N_K1} modeli x 5 zbiorow x 4 ziarna x 25", "II", N_K1 * 5 * 4 * 25),
        ("K2 Thompson kontekstowy: 8 zbiorow x 8 ziaren x 25", "II", 8 * 8 * 25),
        ("K3 badanie porownawcze: 12 x 5 x 3 x 25", "II", 12 * 5 * 3 * 25),
    ]
    print(f"\n{'badanie':<70}{'iteracje':>9}{'h przy 32':>14}")
    sumy = {"I": 0, "II": 0}
    for nazwa, cz, n in plan:
        sumy[cz] += n
        print(f"{nazwa:<70}{n:>9}{n * MIN_NA_ITER[0] / 60 / 32:>7.1f}-{n * MIN_NA_ITER[1] / 60 / 32:<6.1f}")
    for cz, n in sumy.items():
        print(f"{'RAZEM czesc ' + cz:<70}{n:>9}{n * MIN_NA_ITER[0] / 60 / 32:>7.1f}-"
              f"{n * MIN_NA_ITER[1] / 60 / 32:<6.1f}")
    tot = sum(sumy.values())
    print(f"{'RAZEM':<70}{tot:>9}")
    for w in (32, 64):
        print(f"  przy {w} procesach: {tot * MIN_NA_ITER[0] / 60 / w / 24:.1f}-"
              f"{tot * MIN_NA_ITER[1] / 60 / w / 24:.1f} doby")


def lejek():
    """Ile kosztuja wszystkie modele, a ile lejek: przesiew wszystkich, dalej tylko czesc."""
    print("\n" + "=" * 78 + "\nLEJEK MODELI\n" + "=" * 78)
    PILOT, K1A, K1B = 3 * 2 * 25, 2 * 3 * 9 * 20, 5 * 4 * 25
    na_model = PILOT + K1A + K1B

    def h(n):
        return f"{n * MIN_NA_ITER[0] / 60 / 32:.1f}-{n * MIN_NA_ITER[1] / 60 / 32:.1f} h"

    print(f"jeden model przez wszystko (pilotaz + K1a + K1b): {na_model} iter., {h(na_model)}")
    print(f"  w tym pilotaz {PILOT}, K1a {K1A}, K1b {K1B}")

    warianty = [
        ("A: wszystkie 7 modeli przez wszystko", 7, 7),
        ("B: przesiew 7, dalej top 3 + dwa modele 9B", 7, 5),
        ("C: przesiew 7, dalej tylko top 3", 7, 3),
    ]
    print(f"\n{'wariant':<46}{'iteracje':>9}  {'czas przy 32 proc.':>18}")
    for nazwa, przesiew, dalej in warianty:
        n = przesiew * PILOT + dalej * (K1A + K1B)
        print(f"{nazwa:<46}{n:>9}  {h(n):>18}")

    print("\nprzesiew dwustopniowy:")
    s1 = 7 * 2 * 1 * 25
    print(f"  stopien 1: 7 modeli x 2 zbiory x 1 ziarno x 25 = {s1} iter., {h(s1)}")
    print(f"    odrzuca modele, ktore nie generuja dzialajacego kodu (jak 4B)")
    for przezyje in (5, 4):
        s2 = przezyje * 3 * 2 * 25
        print(f"  stopien 2: {przezyje} ocalalych x 3 zbiory x 2 ziarna x 25 = {s2} iter., {h(s2)}")

    print("\nczy przesiew rozroznia modele (95% przedzial, +/- 1,96 SE):")
    for n in (50, 150):
        for nazwa, v in (("eps = 0,8", 0.8), ("p = 0,18", 0.18)):
            se = sqrt(v * (1 - v) / n)
            print(f"  n = {n:>3} na model, {nazwa}: +/- {1.96 * se:.3f}  "
                  f"-> rozroznialna roznica miedzy dwoma modelami ok. {1.96 * se * sqrt(2):.3f}")


if __name__ == "__main__":
    main()
    plan_z_zapasem()
    lejek()

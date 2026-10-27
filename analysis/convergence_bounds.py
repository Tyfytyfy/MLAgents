"""Wszystkie liczby z docs/czytaj/14_teoria_zbieznosci.md - jedno zrodlo, zadnej interpolacji.

Twierdzenie 2 (gorna):  q = eta*eps*p/K,  E[tau] <= m/q,  P(tau<=T) >= P(Bin(T,q) >= m)
Twierdzenie 3 (dolna):  c = kappa*p/K,    E[tau] >= m * sum_s (1 - c*s)_+ >= m*K/(2*kappa*p),
                        P(tau<=T) <= (c*T)^m / m!   (dla c*T <= 1; zdominowanie Irwina-Halla)
    (wersja w dok. 11 rozdz. 5.1 uzywala T*P(tau>T) i dawala K/(4 kappa p) - o czynnik 2 slabiej)
Twierdzenie 4 (dychotomia, m = 1, stale eps), z jawnymi stalymi:
    F0:  K/(2 eps p) <= E[tau]* <= K/(eps p)
    F1:  K*max(1/(2p), 1/(2 eps)) <= E[tau]* <= e/(e-1) * K * (1/p + 1/eps + 1)
    dolna granica F1: E[tau] >= max(K/(2p), K/(2*eps_max)) >= (K/4)(1/p + 1/eps_max)

Parametry sa ILUSTRACJAMI rzedu zmierzonych, NIE certyfikatami: (Z2) i (Z3) wymagaja
ograniczen dla kazdej historii, a eps_min i p to dolne granice ufnosci SREDNICH
(dokument 14, rozdz. 6.5).

Uzycie: python -m analysis.convergence_bounds
"""

from math import e as E_NUM, factorial

from scipy import stats

K, T = 9, 25
ETA = 0.10
EPS_MIN = 0.586        # dolna granica ufnosci eps dla `ensemble` (90%, analysis/epsilon_structure.py)
EPS_MAX = 0.926        # eps przy pierwszym zamowieniu akcji
KAPPA = 0.832          # udzial rund ze swieza proba jakiejkolwiek akcji
P_LCB = {0.005: 0.2173780, 0.010: 0.1580390, 0.020: 0.0874420}   # Wilson, rozdz. 9 dok. 11


def gorna(eta, eps, p, m):
    q = eta * eps * p / K
    return q, m / q, 1 - stats.binom.cdf(m - 1, T, q)


def dolna(kappa, p, m):
    """Granica dolna: E[tau] >= m * sum_{s>=0} (1 - c s)_+, bo P(D_i <= s) <= c s dla kazdej bramy."""
    c = kappa * p / K
    n = int(1 / c)
    e_dolne = m * (n + 1) * (1 - c * n / 2)
    sufit = (c * T) ** m / factorial(m) if c * T <= 1 else float("nan")
    return c, e_dolne, sufit


def main():
    print(f"K={K}, T={T}, eta={ETA}, eps_min={EPS_MIN}, kappa={KAPPA}, eps_max={EPS_MAX}\n")

    print("=== Tw. 2 i Tw. 3 przy Delta = 0,005 (p = 0,2173780)")
    p = P_LCB[0.005]
    print(f"{'m':>3}{'gorna E[tau] eta=0,1':>22}{'gorna eta=1':>13}{'dolna E[tau]':>14}"
          f"{'P>= eta=0,1':>13}{'P>= eta=1':>11}{'sufit P<=':>11}{'wykorz. eta=1':>15}")
    for m in (1, 2, 3):
        _, g01, pr01 = gorna(ETA, EPS_MIN, p, m)
        _, g1, pr1 = gorna(1.0, EPS_MIN, p, m)
        _, d, suf = dolna(EPS_MIN, p, m)
        print(f"{m:>3}{g01:>22.1f}{g1:>13.1f}{d:>14.1f}{pr01:>13.4f}{pr1:>11.4f}"
              f"{suf:>11.4f}{pr1 / suf:>15.0%}")

    print("\n=== zaleznosc od progu Delta (m = 1)")
    print(f"{'Delta':>7}{'p':>11}{'dolna E[tau]':>14}{'sufit P(tau<=25)':>18}{'gorna eta=1':>13}")
    for dmin, p in P_LCB.items():
        _, d, suf = dolna(EPS_MIN, p, 1)
        _, g1, _ = gorna(1.0, EPS_MIN, p, 1)
        print(f"{dmin:>7.3f}{p:>11.7f}{d:>14.1f}{suf:>18.4f}{g1:>13.1f}")

    print("\n=== Tw. 3 z kappa zamiast eps (kanal z podstawieniami, m = 1, Delta = 0,005)")
    p = P_LCB[0.005]
    _, d, suf = dolna(KAPPA, p, 1)
    print(f"  E[tau] >= {d:.1f},  sufit P(tau<=25) <= {suf:.4f}")

    print("\n=== Tw. 4: przedzialy z JAWNYMI stalymi (m = 1, stale eps), czynnik przy K")
    print("  F0: [1/(2 eps p), 1/(eps p)]")
    print("  F1: [max(1/(2p), 1/(2 eps)), e/(e-1) * (1/p + 1/eps + 1)]")
    p = P_LCB[0.005]
    c = E_NUM / (E_NUM - 1)
    print(f"{'eps':>8}{'F0 dol':>9}{'F0 gor':>9}{'F1 dol':>9}{'F1 gor':>9}  rozdzielone?")
    for eps in (0.807, EPS_MIN, 0.3, 0.1, 0.08, 0.05, 0.02):
        f0d, f0g = 1 / (2 * eps * p), 1 / (eps * p)
        f1d, f1g = max(1 / (2 * p), 1 / (2 * eps)), c * (1 / p + 1 / eps + 1)
        roz = "TAK (F0 > F1)" if f0d > f1g else "nie - przedzialy sie nakladaja"
        print(f"{eps:>8.3f}{f0d:>9.2f}{f0g:>9.2f}{f1d:>9.2f}{f1g:>9.2f}  {roz}")
    # prog rozdzielenia: 1/(2 eps p) > c(1/eps + 1/p + 1)  <=>  eps < (1/(2p) - c) / (c (1/p + 1))
    prog = (1 / (2 * p) - c) / (c * (1 / p + 1))
    print(f"  dowodliwe rozdzielenie przy tych stalych dla eps < {prog:.3f}")

    print("\n=== luka dla RZECZYWISTEGO kanalu z podstawieniami (m = 1, eta = 1)")
    _, g1, _ = gorna(1.0, EPS_MIN, P_LCB[0.005], 1)
    _, dk, _ = dolna(KAPPA, P_LCB[0.005], 1)
    print(f"  gorna z eps_min: {g1:.1f}   dolna z kappa: {dk:.1f}   luka: {g1 / dk:.2f}")

    print("\n=== luka gorna/dolna")
    p = P_LCB[0.005]
    _, g1, _ = gorna(1.0, EPS_MIN, p, 1)
    _, d, _ = dolna(EPS_MIN, p, 1)
    print(f"  przy eta = 1:   gorna/dolna = {g1:.1f}/{d:.1f} = {g1 / d:.2f}  (asymptotycznie 2)")
    print(f"  przy eta = 0,1: asymptotycznie 2/eta = {2 / ETA:.0f}")


if __name__ == "__main__":
    main()

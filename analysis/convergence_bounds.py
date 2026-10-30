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

import numpy as np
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


# ---------------------------------------------------------------- wyostrzenie (dok. 14 §6.6, §7.1)
#
# Przed pierwszym sukcesem trajektoria nie zalezy od ukrytego j, wiec
#     P(D <= T) = E[(1/K) sum_a (1 - (1-p)^{M_a(T)})],   M_a = wykonania akcji a,
# a przy ustalonej liczbie wykonan S = sum_a M_a suma jest najwieksza przy ROWNYM rozlozeniu:
# g(S). g jest rosnaca i wklesla, wiec z Jensena P(D <= T) <= g^(E S) <= g^(kappa T), gdzie g^ to
# interpolacja liniowa g. Sumujac (h = 1 - g^ wypukla, wzor trapezow):
# E[D] >= (E[N_cyk] - (1 - kappa)/2) / kappa.

def g_bal(n: int, k: int = K, p: float = P_LCB[0.005]) -> float:
    """Najwieksze P(sukces w n wykonaniach) przy j jednostajnym: wykonania rozlozone rowno."""
    q, r = divmod(int(n), k)
    return (r * (1 - (1 - p) ** (q + 1)) + (k - r) * (1 - (1 - p) ** q)) / k


def g_hat(x: float, k: int = K, p: float = P_LCB[0.005]) -> float:
    """Interpolacja liniowa g_bal - wklesla i rosnaca."""
    n = int(x)
    return g_bal(n, k, p) + (x - n) * (g_bal(n + 1, k, p) - g_bal(n, k, p))


def en_cyk(k: int = K, p: float = P_LCB[0.005]) -> float:
    """E[liczba wykonan do sukcesu] przy przeszukiwaniu cyklicznym i j jednostajnym."""
    return k * (1 - p) / p + (k + 1) / 2


def dolna_ostra(kappa: float, p: float, m: int, k: int = K) -> float:
    """Tw. 3'(i): E[tau] >= (m/kappa)(E[N_cyk] - (1-kappa)/2) = (m k/(kappa p))(1 - p/2) + m/2.

    Skladnik m/2 (zamiast -1/2 pod nawiasem) pochodzi z recenzji z 30.10.2026: h = 1 - g^ jest
    wypukla, wiec suma po siatce przewyzsza calke/kappa o co najmniej 1/2 (wzor trapezow).
    """
    return m * (en_cyk(k, p) - (1 - kappa) / 2) / kappa


def f0_dokladna(eps: float, p: float, m: int, k: int = K) -> float:
    """Tw. 5: minimaksowe E[tau] w F0 o stalym eps - dokladnie m E[N_cyk]/eps."""
    return m * en_cyk(k, p) / eps


def ogon_ostry(kappa: float, p: float, m: int, T: int, k: int = K) -> float:
    """Tw. 3'(ii): P(tau <= T) <= P(Z_1 + ... + Z_m <= T), Z_i calkowite, P(Z <= s) = g^(kappa s).

    Kazda brama warunkowo stochastycznie dominuje Z (jak w Kroku 6 dowodu Tw. 3), a splot
    na liczbach calkowitych liczymy dokladnie.
    """
    F = np.array([min(1.0, g_hat(kappa * s, k, p)) for s in range(T + 1)])
    pmf = np.diff(np.concatenate([[0.0], F]))          # P(Z = s), s = 0..T (P(Z=0) = 0)
    dist = np.zeros(T + 1)
    dist[0] = 1.0                                       # rozklad sumy zera skladnikow
    for _ in range(m):
        dist = np.convolve(dist, pmf)[:T + 1]
    return float(dist.sum())


def f0_ogon_dokladny(eps: float, p: float, T: int, k: int = K) -> float:
    """Tw. 5 (m = 1): najwieksze P(tau <= T) w F0 o stalym eps = E[g(Bin(T, eps))]."""
    s = np.arange(T + 1)
    return float(np.dot(stats.binom.pmf(s, T, eps), [g_bal(n, k, p) for n in s]))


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


    print("\n=== WYOSTRZENIE (dok. 14 §6.6, §7.1): Tw. 3' i Tw. 5, Delta = 0,005")
    p = P_LCB[0.005]
    print(f"  E[N_cyk] = K(1-p)/p + (K+1)/2 = {en_cyk(K, p):.3f};  1 - p/2 = {1 - p / 2:.4f}")
    print(f"  luka Tw. 2 (eta = 1, m = 1) wobec dolnej ostrej przy kappa = eps_min: "
          f"{gorna(1.0, EPS_MIN, p, 1)[1] / dolna_ostra(EPS_MIN, p, 1):.3f}")
    print(f"{'m':>3}{'dolna stara':>13}{'dolna ostra':>13}{'F0 dokladna':>13}{'gorna eta=1':>13}"
          f"{'gorna/ostra':>13}{'gorna/dokl.':>13}{'sufit stary':>13}{'sufit ostry':>13}"
          f"{'P>= eta=1':>11}{'wykorz.':>9}")
    for m in (1, 2, 3):
        _, d_stara, suf_stary = dolna(EPS_MIN, p, m)
        d_ostra = dolna_ostra(EPS_MIN, p, m)
        dokl = f0_dokladna(EPS_MIN, p, m)
        _, g1, pr1 = gorna(1.0, EPS_MIN, p, m)
        suf = ogon_ostry(EPS_MIN, p, m, T)
        print(f"{m:>3}{d_stara:>13.1f}{d_ostra:>13.1f}{dokl:>13.1f}{g1:>13.1f}{g1 / d_ostra:>13.3f}"
              f"{g1 / dokl:>13.3f}{suf_stary:>13.4f}{suf:>13.4f}{pr1:>11.4f}{pr1 / suf:>9.0%}")
    print(f"  F0, m = 1: najwieksze mozliwe P(tau <= {T}) = {f0_ogon_dokladny(EPS_MIN, p, T):.4f} "
          f"(dokladnie, przeszukiwanie cykliczne z ponowieniem)")
    luka_ostra = gorna(1.0, EPS_MIN, p, 1)[1] / dolna_ostra(EPS_MIN, p, 1)
    print("  luka Tw. 2 (eta = 1) wobec optimum w F0: 1/(1 - p(K-1)/(2K)) = "
          f"{1 / (1 - p * (K - 1) / (2 * K)):.3f};  wobec dolnej ostrej (kappa = eps_min): {luka_ostra:.3f}")
    print(f"  przy podlodze eta: wobec optimum F0 {1 / (ETA * (1 - p * (K - 1) / (2 * K))):.2f}, "
          f"wobec dolnej ostrej {luka_ostra / ETA:.2f}, zamiast 2/eta = {2 / ETA:.0f}")
    _, _, pr1 = gorna(1.0, EPS_MIN, p, 1)
    opt = f0_ogon_dokladny(EPS_MIN, p, T)
    print(f"  gwarancja Tw. 2 (eta = 1, m = 1) P(tau <= {T}) >= {pr1:.4f} to {pr1 / opt:.1%} "
          f"najwiekszego mozliwego {opt:.4f}")

    print("\n  zaleznosc od progu Delta (m = 1)")
    print(f"{'Delta':>7}{'p':>11}{'dolna ostra':>13}{'F0 dokladna':>13}{'sufit ostry':>13}{'gorna eta=1':>13}")
    for dmin, pp in P_LCB.items():
        _, g1, _ = gorna(1.0, EPS_MIN, pp, 1)
        print(f"{dmin:>7.3f}{pp:>11.7f}{dolna_ostra(EPS_MIN, pp, 1):>13.1f}{f0_dokladna(EPS_MIN, pp, 1):>13.1f}"
              f"{ogon_ostry(EPS_MIN, pp, 1, T):>13.4f}{g1:>13.1f}")

    print("\n  kanal z podstawieniami (kappa = 0,832, m = 1): "
          f"dolna ostra {dolna_ostra(KAPPA, p, 1):.1f}, sufit ostry {ogon_ostry(KAPPA, p, 1, T):.4f}, "
          f"luka wobec gornej z eps_min {gorna(1.0, EPS_MIN, p, 1)[1] / dolna_ostra(KAPPA, p, 1):.2f}")

    print("\n  Tw. 4 z ostrzejszymi granicami dolnymi (czynnik przy K)")
    print(f"{'eps':>8}{'F0 dokladna':>13}{'F0 gorna':>10}{'F1 dolna':>10}{'F1 gorna':>10}  rozdzielone?")
    c = E_NUM / (E_NUM - 1)
    for eps in (0.807, EPS_MIN, 0.3, 0.1, 0.05, 0.02):
        f0 = f0_dokladna(eps, p, 1) / K
        f1d = max(dolna_ostra(1.0, p, 1), K / (2 * eps)) / K
        f1g = c * (1 / p + 1 / eps + 1)
        print(f"{eps:>8.3f}{f0:>13.2f}{1 / (eps * p):>10.2f}{f1d:>10.2f}{f1g:>10.2f}  "
              f"{'TAK (F0 > F1)' if f0 > f1g else 'nie'}")
    # prog: E[N_cyk]/(eps K) > c(1/p + 1/eps + 1)  <=>  eps < (E[N_cyk]/K - c) / (c (1/p + 1))
    prog = (en_cyk(K, p) / K - c) / (c * (1 / p + 1))
    print(f"  dowodliwe rozdzielenie F0 > F1 dla eps < {prog:.3f} (wczesniej 0,081)")


if __name__ == "__main__":
    main()

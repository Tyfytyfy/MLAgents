"""Wyostrzona granica dolna (Tw. 3') i dokladna zlozonosc w F0 (Tw. 5) - sprawdzenie wprost.

Male K pozwalaja przejrzec WSZYSTKIE rozlozenia wykonan i wszystkie strategie deterministyczne,
wiec kazdy krok dowodu ma tu niezalezny odpowiednik liczony bez wzoru.
"""

import itertools

import numpy as np
import pytest

from analysis.convergence_bounds import (dolna, dolna_ostra, en_cyk, f0_dokladna, f0_ogon_dokladny,
                                         g_bal, g_hat, ogon_ostry)

P = 0.2173780


@pytest.mark.parametrize("k", [2, 3, 5])
@pytest.mark.parametrize("p", [0.1, P, 0.6])
def test_rowne_rozlozenie_jest_najlepsze(k, p):
    # g_bal(n) = max po wszystkich rozlozeniach n wykonan na k akcji
    for n in range(0, 3 * k + 2):
        najl = max(sum(1 - (1 - p) ** m for m in alok) / k
                   for alok in itertools.product(range(n + 1), repeat=k) if sum(alok) == n)
        assert g_bal(n, k, p) == pytest.approx(najl, abs=1e-12)


@pytest.mark.parametrize("p", [0.1, P, 0.6])
def test_g_rosnaca_i_wklesla(p):
    d = np.diff([g_bal(n, 9, p) for n in range(60)])
    assert (d > 0).all()
    assert (np.diff(d) <= 1e-15).all()
    # interpolacja przechodzi przez wezly i lezy pomiedzy nimi
    assert g_hat(7.0, 9, p) == pytest.approx(g_bal(7, 9, p))
    assert g_bal(7, 9, p) <= g_hat(7.4, 9, p) <= g_bal(8, 9, p)


@pytest.mark.parametrize("k,p", [(9, P), (3, 0.5), (5, 0.1)])
def test_en_cyk_to_suma_ogona(k, p):
    # E[N_cyk] = sum_{n>=0} P(N_cyk > n) = sum_n (1 - g_bal(n))
    suma = sum(1 - g_bal(n, k, p) for n in range(20000))
    assert en_cyk(k, p) == pytest.approx(suma, rel=1e-9)


def test_ostra_mocniejsza_od_starej_i_slabsza_od_dokladnej():
    for kappa in (0.05, 0.3, 0.586, 0.832, 1.0):
        for m in (1, 2, 3):
            _, stara, _ = dolna(kappa, P, m)
            assert stara < dolna_ostra(kappa, P, m)
            assert dolna_ostra(kappa, P, m) < f0_dokladna(kappa, P, m)
    # zamkniety wzor: (m K/(kappa p)) (1 - p/2)
    assert dolna_ostra(0.586, P, 2) == pytest.approx(2 * 9 / (0.586 * P) * (1 - P / 2))


def test_ogon_m1_to_g_hat():
    assert ogon_ostry(0.586, P, 1, 25) == pytest.approx(g_hat(0.586 * 25))


def test_ogon_ostry_nie_slabszy_od_irwina_halla():
    for m in (1, 2, 3):
        _, _, ih = dolna(0.586, P, m)
        assert ogon_ostry(0.586, P, m, 25) <= ih + 1e-12


def _optimum_f0_brutalnie(k, p, eps, T):
    """max po strategiach P(tau <= T) w F0, m = 1, przez programowanie dynamiczne.

    Stan: wektor liczby nieudanych wykonan kazdej akcji (posterior j zalezy tylko od niego).
    Runda: zamawiamy a; z eps wykonanie (sukces z p, jesli j = a), inaczej nic.
    """
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def V(stan, t):
        if t == 0:
            return 0.0
        w = [(1 - p) ** n for n in stan]
        z = sum(w)
        najl = 0.0
        for a in range(k):
            ps = w[a] / z * p                        # P(sukces | wykonanie a, stan)
            nowy = tuple(sorted(stan[:a] + (stan[a] + 1,) + stan[a + 1:]))
            wart = eps * (ps + (1 - ps) * V(nowy, t - 1)) + (1 - eps) * V(stan, t - 1)
            najl = max(najl, wart)
        return najl

    return V(tuple([0] * k), T)


@pytest.mark.parametrize("k,p,eps,T", [(3, 0.5, 0.7, 6), (3, P, 0.586, 8), (4, 0.3, 1.0, 7)])
def test_tw5_ogon_rowny_optimum_po_wszystkich_strategiach(k, p, eps, T):
    # Tw. 5 (m = 1): max P(tau <= T) = E[g(Bin(T, eps))] - porownanie z pelnym DP
    assert f0_ogon_dokladny(eps, p, T, k) == pytest.approx(_optimum_f0_brutalnie(k, p, eps, T), abs=1e-12)


def test_tw5_wartosc_oczekiwana_z_ogona():
    # E[tau]* = sum_T (1 - max P(tau <= T)), bo jedna strategia (cykl z ponowieniem) osiaga
    # maksimum dla wszystkich T naraz
    k, p, eps = 3, 0.5, 0.7
    suma = sum(1 - f0_ogon_dokladny(eps, p, T, k) for T in range(400))
    assert f0_dokladna(eps, p, 1, k) == pytest.approx(suma, rel=1e-9)

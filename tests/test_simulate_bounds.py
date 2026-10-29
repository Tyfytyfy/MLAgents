"""Badanie Z2: poprawnosc samego symulatora na przypadkach o znanej odpowiedzi."""

import numpy as np

from analysis.simulate_bounds import K, kappa, ocen, simulate, tw2, tw3

P = 0.2173780


def test_jednostajny_f0_to_rozklad_geometryczny():
    # sukces w rundzie z p-stwem eps*p/K niezaleznie od historii -> E[tau] = K/(eps p)
    tau = simulate("uniform", "F0", 0.586, P, 1, 40000, seed=1)
    oczek = K / (0.586 * P)
    assert abs(tau.mean() - oczek) < 4 * oczek / np.sqrt(tau.size)
    # i ogon geometryczny
    T = 50
    q = 0.586 * P / K
    assert abs((tau > T).mean() - (1 - q) ** T) < 0.01


def test_m_bram_sumuje_czasy():
    tau1 = simulate("uniform", "F0", 0.807, P, 1, 20000, seed=2)
    tau3 = simulate("uniform", "F0", 0.807, P, 3, 20000, seed=3)
    assert abs(tau3.mean() / tau1.mean() - 3) < 0.1


def test_powtarzalnosc():
    a = simulate("floor_ts", "subst", 0.3, P, 2, 500, seed=7)
    b = simulate("floor_ts", "subst", 0.3, P, 2, 500, seed=7)
    assert np.array_equal(a, b)


def test_f1_szybszy_niz_f0_dla_slabego_wykonawcy():
    # w F1 nieudane zamowienie daje swieza probe poprzedniej akcji - dychotomia Tw. 4
    f0 = simulate("cyclic", "F0", 0.1, P, 1, 5000, seed=4).mean()
    f1 = simulate("cyclic_hold", "F1", 0.1, P, 1, 5000, seed=5).mean()
    assert f1 < f0 / 2


def test_kappa_kanalow():
    assert kappa("F0", 0.3) == 0.3 and kappa("F1", 0.3) == 1.0
    assert kappa("subst", 0.3) == 0.3 + 0.7 * 0.5
    assert kappa("rot", 0.3) == 0.926


def test_wzory_granic():
    assert np.isclose(tw2(0.1, 0.586, P, 2)["E_gorna"], 2 * K / (0.1 * 0.586 * P))
    d = tw3(0.586, P, 1)
    assert d["E_dolna"] >= d["E_dolna_prosta"]          # suma >= K/(2 kappa p), Krok 5
    assert d["sufit"](d["T_ogona"]) <= 0.5


def test_ocena_wykrywa_naruszenie():
    # sztuczne tau duzo krotsze od granicy dolnej musi zostac oznaczone
    cell = {"controller": "cyclic", "channel": "F0", "eps": 0.586, "p": P, "m": 1, "eta": 0.1}
    spr = ocen(cell, np.ones(1000, dtype=int))
    assert any(s["naruszenie"] and s["granica"].startswith("Tw3 E") for s in spr)
    spr = ocen(cell, simulate("cyclic", "F0", 0.586, P, 1, 3000, seed=6))
    assert not any(s["naruszenie"] for s in spr)

import numpy as np

from analysis.convergence_study import (bootstrap_pairs, clopper_pearson, equivalence_test, holm,
                                        leader_path, survival_curve, time_to_target)


def test_lider_pomija_nieudane_i_nie_spada():
    proby = [{"status": "rejected", "iteration": 0, "accuracy": None},
             {"status": "success", "iteration": 1, "accuracy": 0.7},
             {"status": "success", "iteration": 2, "accuracy": 0.6},
             {"status": "success", "iteration": 3, "accuracy": 0.8}]
    assert leader_path(proby) == [(1, 0.7), (2, 0.7), (3, 0.8)]


def test_czas_do_celu_liczony_od_jedynki_i_uciety():
    sciezka = [(0, 0.7), (4, 0.8)]
    assert time_to_target(sciezka, 0.7) == (1, True)
    assert time_to_target(sciezka, 0.8) == (5, True)
    assert time_to_target(sciezka, 0.9) == (25, False)


def test_kaplan_meier_z_ucieciem_w_horyzoncie_to_empiryczny_ogon():
    krzywa = survival_curve([1, 2, 3, 3], [True, True, False, False], horizon=3)
    assert krzywa == [0.75, 0.5, 0.5]


def test_clopper_pearson_na_krancach():
    assert clopper_pearson(0, 10)[0] == 0.0 and clopper_pearson(10, 10)[1] == 1.0
    niska, wysoka = clopper_pearson(5, 10)
    assert niska < 0.5 < wysoka


def test_bootstrap_nie_miesza_zbiorow():
    wynik = bootstrap_pairs({"a": [0.0, 0.0], "b": [1.0, 1.0]}, n_boot=50)
    assert np.allclose(wynik, 0.5)


def test_rownowaznosc_wymaga_waskiego_przedzialu():
    rng = np.random.default_rng(1)
    male = {"a": list(rng.normal(0, 0.002, 40))}
    duze = {"a": list(rng.normal(0.02, 0.002, 40))}
    assert equivalence_test(male)["p_tost"] < 0.05
    assert equivalence_test(duze)["p_tost"] > 0.5


def test_holm_monotoniczny():
    wynik = holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert wynik["a"]["p_holm"] == 0.03 and wynik["b"]["p_holm"] == 0.08
    assert wynik["a"]["rejected"] and not wynik["b"]["rejected"]

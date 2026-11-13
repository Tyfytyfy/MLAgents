"""Z-przewidywanie: wzory i testy na małych przykładach liczonych ręcznie."""

import numpy as np
from scipy import stats

from analysis.prediction_test import auc, expected_max, mcnemar, stratified_exact, table


def test_oczekiwane_maksimum():
    assert expected_max([0.5, 0.7], 1) == 0.6
    # dwa losowania z {0,1}: max = 1 z prawdopodobieństwem 3/4
    assert abs(expected_max([0.0, 1.0], 2) - 0.75) < 1e-12
    assert abs(expected_max([3.0] * 5, 25) - 3.0) < 1e-12


def test_warstwowy_jedna_warstwa_to_fisher():
    a, b, c, d = 4, 1, 1, 4
    p_strat = stratified_exact([(a, b, c, d)])["p_one_sided"]
    p_fisher = stats.fisher_exact([[a, b], [c, d]], alternative="greater")[1]
    assert abs(p_strat - p_fisher) < 1e-12


def test_warstwa_bez_zmiennosci_nic_nie_wnosi():
    base = stratified_exact([(4, 1, 1, 4)])
    more = stratified_exact([(4, 1, 1, 4), (3, 0, 5, 0)])   # wszystkie doszły: bez informacji
    assert more["informative_strata"] == 1 and abs(more["p_one_sided"] - base["p_one_sided"]) < 1e-12
    assert stratified_exact([(3, 0, 5, 0)])["p_one_sided"] is None


def test_auc_i_mcnemar():
    assert auc(np.array([3.0, 2.0, 1.0]), np.array([1, 1, 0])) == 1.0
    assert auc(np.array([1.0, 1.0]), np.array([1, 0])) == 0.5
    assert auc(np.array([1.0]), np.array([1])) is None
    rows = [{"p1": True, "p2": False, "reached": True}, {"p1": True, "p2": True, "reached": True}]
    m = mcnemar(rows, "p1", "p2")
    assert m["only_first_correct"] == 1 and m["only_second_correct"] == 0


def test_tabela_liczy_naruszenia_reguly():
    rows = [{"dataset": "a", "reached": True, "p": False}, {"dataset": "a", "reached": False, "p": False},
            {"dataset": "a", "reached": True, "p": True}]
    t = table(rows, "p")
    assert t["violations_rule"] == 1 and t["pred_reached"] == 1 and t["nopred_not"] == 1

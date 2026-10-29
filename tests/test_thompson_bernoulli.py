"""Zadanie 0.4: bernoullizacja aktualizacji Thompsona (docs/czytaj/15 Z0).

Cytowana teoria (Agrawal-Goyal) zaklada nagrody 0/1. Nagroda ulamkowa r jest zamieniana
na probe Bernoulliego z prawdopodobienstwem r: przyrost alpha jest calkowity, a jego
srednia wynosi r.
"""

import numpy as np
import pytest

from mlagents.control import get_controller
from mlagents.control.thompson import ThompsonController


def test_domyslnie_aktualizacja_ulamkowa_bez_zmian():
    c = ThompsonController(seed=0, reward_scale="unit")
    c.update("ensemble", 0.3)
    i = c.strategies.index("ensemble")
    assert c.alpha[i] == pytest.approx(1.3)
    assert c.beta[i] == pytest.approx(1.7)


def test_bernoulli_przyrosty_calkowite_i_sumuja_sie_do_jednego():
    c = ThompsonController(seed=1, reward_scale="unit", bernoulli=True)
    i = c.strategies.index("ensemble")
    for _ in range(50):
        a0, b0 = c.alpha[i], c.beta[i]
        c.update("ensemble", 0.3)
        da, db = c.alpha[i] - a0, c.beta[i] - b0
        assert da in (0.0, 1.0)
        assert da + db == 1.0


@pytest.mark.parametrize("r", [0.0, 0.1, 0.3, 0.5, 0.9, 1.0])
def test_bernoulli_sredni_przyrost_alpha_rowny_nagrodzie(r):
    n = 20_000
    c = ThompsonController(seed=2, reward_scale="unit", bernoulli=True)
    i = c.strategies.index("HYPERPARAMETERS")
    for _ in range(n):
        c.update("HYPERPARAMETERS", r)
    sredni = (c.alpha[i] - 1.0) / n
    # 5 odchylen standardowych sredniej z n prob Bernoulliego
    tol = 5 * np.sqrt(max(r * (1 - r), 1e-12) / n) + 1e-12
    assert abs(sredni - r) <= tol


def test_bernoulli_skala_signed_mapuje_przed_losowaniem():
    n = 20_000
    c = ThompsonController(seed=3, reward_scale="signed", bernoulli=True)
    i = c.strategies.index("ensemble")
    for _ in range(n):
        c.update("ensemble", 0.0)          # (0 + 1) / 2 = 0,5
    assert abs((c.alpha[i] - 1.0) / n - 0.5) <= 5 * np.sqrt(0.25 / n)


def test_bernoulli_powtarzalny_przy_tym_samym_ziarnie():
    def przebieg():
        c = ThompsonController(seed=7, reward_scale="unit", bernoulli=True)
        for r in (0.2, 0.7, 0.4, 0.9):
            c.update("ensemble", r)
        return c.alpha.copy()
    assert np.array_equal(przebieg(), przebieg())


def test_fabryka_przekazuje_flage():
    assert get_controller("thompson", seed=0, bernoulli=True).bernoulli is True
    assert get_controller("thompson", seed=0).bernoulli is False
    # flaga nie moze zgubic innych argumentow przez awaryjna sciezke fabryki
    c = get_controller("thompson", seed=0, bernoulli=True, eta=0.25, reward_scale="unit")
    assert (c.eta, c.reward_scale) == (0.25, "unit")


def test_fabryka_nie_psuje_sterownikow_bez_flagi():
    # random i lints nie maja bernoullizacji - fabryka nie moze sie na nich wywrocic
    get_controller("random", seed=0, bernoulli=True)
    get_controller("lints", seed=0, bernoulli=True)


def test_runner_przekazuje_flage_do_stanu(tmp_path):
    from experiments.run_controller_study import build_state
    (tmp_path / "d.csv").write_text("a,b,y\n1,2,0\n3,4,1\n", encoding="utf-8")
    cfg = {"_dataset_path": tmp_path / "d.csv", "dataset_name": "d", "objective": "x"}
    st = build_state(cfg, {}, "thompson", 0, None, tmp_path, 5, bernoulli=True)
    assert st["bernoulli_updates"] is True
    assert build_state(cfg, {}, "thompson", 0, None, tmp_path, 5)["bernoulli_updates"] is False

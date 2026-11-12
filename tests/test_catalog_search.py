"""Akcja G: losowanie z katalogu nie zależy od stanu i daje działający potok."""

import numpy as np
import pandas as pd

from analysis.catalog_search import FAMILIES, build_pipeline, cv_score, sample_config, summarize


def test_losowania_powtarzalne_i_niezalezne_od_historii():
    a = [sample_config(np.random.default_rng(7)) for _ in range(1)]
    b = [sample_config(np.random.default_rng(7)) for _ in range(1)]
    assert a == b
    rng = np.random.default_rng(0)
    fams = {sample_config(rng)["family"] for _ in range(400)}
    assert fams == set(FAMILIES)   # każda rodzina ma dodatnie prawdopodobieństwo


def test_kazda_rodzina_daje_potok_ktory_sie_uczy():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(120, 4)))
    y = (X[0] + X[1] > 0).astype(int).to_numpy()
    folds = [(np.arange(0, 90), np.arange(90, 120))]
    seen = set()
    while seen != set(FAMILIES):
        c = sample_config(rng)
        if c["family"] in seen:
            continue
        seen.add(c["family"])
        assert 0.5 < cv_score(build_pipeline(c, threads=1), X, y, folds) <= 1.0


def test_p_g_i_sufit():
    s = summarize([0.79, 0.80, 0.81, 0.78], target=0.80)
    assert s["ceiling"] == 0.81 and s["hits"] == 2 and s["p_G"] == 0.5
    assert 0 < s["p_G_lb"] < 0.5 < s["p_G_ub"] < 1
    assert summarize([0.7, 0.71], target=0.8)["p_G_lb"] == 0.0

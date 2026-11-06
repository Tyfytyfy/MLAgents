import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from mlagents.codegen.evaluation_template import N_SPLITS_INNER, TEST_FRACTION
from mlagents.probe import node
from mlagents.probe.portfolio import _prepare


def _csv(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=300)
    # kolumna "row" pozwala rozpoznać, które wiersze widziała sonda
    df = pd.DataFrame({"row": np.arange(300), "x": x, "t": (x > 0).astype(int)})
    sciezka = tmp_path / "d.csv"
    df.to_csv(sciezka, index=False)
    return str(sciezka), df


def test_sonda_nie_widzi_wierszy_testowych_i_dzieli_jak_szablon(tmp_path):
    sciezka, df = _csv(tmp_path)
    for ziarno in (0, 3):
        # dokładnie to samo wywołanie co w szablonie oceny
        _, test = train_test_split(np.arange(len(df)), test_size=TEST_FRACTION,
                                   random_state=ziarno, stratify=np.asarray(df["t"]))
        X, _ = _prepare(sciezka, "t", split_seed=ziarno)
        assert set(X["row"]) == set(range(300)) - set(test)


def test_bez_ziarna_sonda_widzi_caly_zbior(tmp_path):
    sciezka, _ = _csv(tmp_path)
    X, _ = _prepare(sciezka, "t")
    assert len(X) == 300


def test_wezel_przekazuje_protokol(tmp_path, monkeypatch):
    sciezka, _ = _csv(tmp_path)
    wywolania = []

    def falszywa(csv, target, with_scalers=False, n_splits=None, split_seed=None):
        wywolania.append((n_splits, split_seed))
        return []

    monkeypatch.setattr(node, "run_portfolio", falszywa)
    stan = {"data_file_path": sciezka, "target_analysis": {"target_variable": "t"}}
    node.portfolio_probe_node({**stan, "protocol": "holdout622", "split_seed": 0})
    node.portfolio_probe_node({**stan, "protocol": "cv10", "split_seed": 0})
    assert wywolania == [(N_SPLITS_INNER, 0), (10, None)]

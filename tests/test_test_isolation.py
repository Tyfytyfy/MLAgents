"""Protokol 6:2:2: wynik testowy nie moze trafic do modelu jezykowego."""

from mlagents.codegen.evaluation_template import hide_test, strip_test_lines

METRYKI = {"accuracy": 0.81, "folds": [], "test": {"accuracy": 0.7777, "n_test": 170}}


def test_metryki_bez_testu():
    assert hide_test(METRYKI) == {"accuracy": 0.81, "folds": []}
    assert "test" in METRYKI          # oryginal zostaje dla analizy po przebiegu
    assert hide_test(None) is None and hide_test({}) == {}


def test_logi_bez_linii_testowej():
    logi = 'Accuracy: 0.81\nTEST_JSON: {"accuracy": 0.7777}\nFold std: 0.01'
    assert strip_test_lines(logi) == "Accuracy: 0.81\nFold std: 0.01"
    assert strip_test_lines("") == "" and strip_test_lines(None) is None


def test_prompt_wyboru_algorytmu_nie_widzi_testu():
    from mlagents.agent_utils.code_generator_utils import create_algorithm_selection_prompt
    prompt = create_algorithm_selection_prompt(
        "model = LogisticRegression()", [{"algorithm": "LogisticRegression", "metrics": METRYKI}],
        {"problem_type": "classification"}, {})
    assert "0.81" in prompt and "0.7777" not in prompt and "n_test" not in prompt


def test_ziarno_podzialu_trafia_do_szablonu():
    from mlagents.codegen.evaluation_template import enforce_evaluation_protocol
    kod = _SZKIELET
    for ziarno in (0, 3):
        wynik = enforce_evaluation_protocol(kod, protocol="holdout622", split_seed=ziarno)[0]
        assert f"random_state={ziarno}," in wynik


_SZKIELET = """# === IMPORTS_START ===
import pandas as pd
from sklearn.linear_model import LogisticRegression
# === IMPORTS_END ===
# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')
X, y = data.drop(columns=['t']), data['t']
# === DATA_LOADING_END ===
# === FEATURE_ENGINEERING_START ===
# === FEATURE_ENGINEERING_END ===
# === DATA_SPLITTING_START ===
# === DATA_SPLITTING_END ===
# === HYPERPARAMETERS_START ===
model = LogisticRegression()
# === HYPERPARAMETERS_END ===
# === MODEL_TRAINING_START ===
# === MODEL_TRAINING_END ===
# === PREDICTION_START ===
# === PREDICTION_END ===
"""


def test_predykcje_kolumnowe_nie_gubia_wyniku_testowego(tmp_path):
    # Z4 mfeat seed12 eta0.1: model zwracal predykcje (n, 1) i caly wynik testowy przepadal
    import json
    import subprocess
    import sys

    import numpy as np
    import pandas as pd
    from mlagents.codegen.evaluation_template import enforce_evaluation_protocol

    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    pd.DataFrame({"a": X[:, 0], "b": X[:, 1], "c": X[:, 2], "t": (X[:, 0] > 0).astype(int)}).to_csv(
        tmp_path / "data.csv", index=False)
    kod = _SZKIELET.replace("model = LogisticRegression()", """class Kolumnowy(LogisticRegression):
    def predict(self, X):
        return super().predict(X).reshape(-1, 1)
model = Kolumnowy()""")
    skrypt = enforce_evaluation_protocol(kod, protocol="holdout622", split_seed=1)[0]
    (tmp_path / "s.py").write_text(skrypt)
    out = subprocess.run([sys.executable, "s.py"], cwd=tmp_path, capture_output=True, text=True).stdout
    linie = [l for l in out.splitlines() if l.startswith("TEST_JSON:")]
    wynik = json.loads(linie[-1].split(":", 1)[1])
    assert "error" not in wynik and wynik["accuracy"] > 0.8

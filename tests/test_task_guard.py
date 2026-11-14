"""Strażnik zadania: kod nie może zmienić zadania (klas ani wierszy) przed oceną.

Z4 steel-plates-fault, η = 1, ziarno 13: kod lidera „brał pierwsze dwie klasy” z siedmiu
i usuwał resztę wierszy; selekcja 0,97 i test 1,0 dotyczyły innego zadania (dok. 19, 14.11.2026).
"""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from mlagents.codegen.evaluation_template import enforce_evaluation_protocol, task_guard_from_data

_KOD = """# === IMPORTS_START ===
import pandas as pd
from sklearn.linear_model import LogisticRegression
# === IMPORTS_END ===
# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')
X, y = data.drop(columns=['t']), data['t']
{zmiana}
# === DATA_LOADING_END ===
# === DATA_SPLITTING_START ===
# === DATA_SPLITTING_END ===
# === HYPERPARAMETERS_START ===
model = LogisticRegression(max_iter=500)
# === HYPERPARAMETERS_END ===
# === MODEL_TRAINING_START ===
# === MODEL_TRAINING_END ===
# === PREDICTION_START ===
# === PREDICTION_END ===
"""

# dokładnie wzorzec z Z4 (steel s13 η = 1, iteracja 2)
_DWIE_KLASY = """y = y.astype(str)
unique_vals = y.unique()
y = y.map({unique_vals[0]: 0, unique_vals[1]: 1}).dropna()
X = X.loc[y.index]"""


@pytest.fixture
def dane(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    klasa = np.array(["a", "b", "c"])[np.digitize(X[:, 0], [-0.4, 0.4])]
    pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "x3": X[:, 2], "t": klasa}).to_csv(tmp_path / "data.csv", index=False)
    return tmp_path


def _uruchom(katalog, zmiana, protocol):
    straznik = task_guard_from_data(str(katalog / "data.csv"), "t")
    kod = enforce_evaluation_protocol(_KOD.format(zmiana=zmiana), protocol=protocol, split_seed=1,
                                      task_guard=straznik)[0]
    (katalog / "s.py").write_text(kod)
    return subprocess.run([sys.executable, "s.py"], cwd=katalog, capture_output=True, text=True)


def test_straznik_z_danych():
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        pd.DataFrame({"x": [1, 2, 3, 4, 5], "t": ["a", "b", "a", None, "c"]}).to_csv(os.path.join(d, "data.csv"), index=False)
        g = task_guard_from_data(os.path.join(d, "data.csv"), "t")
        assert g == {"n_rows": 4, "class_counts": [1, 1, 2]}   # pusta komórka to brak
        assert task_guard_from_data(os.path.join(d, "data.csv"), "brak") is None


@pytest.mark.parametrize("protocol", ["cv10", "holdout622"])
def test_zmiana_zadania_jest_odrzucana(dane, protocol):
    wynik = _uruchom(dane, _DWIE_KLASY, protocol)
    assert wynik.returncode != 0 and "ZMIANA ZADANIA" in wynik.stderr


@pytest.mark.parametrize("protocol", ["cv10", "holdout622"])
def test_zgodne_zadanie_przechodzi_takze_po_przekodowaniu_etykiet(dane, protocol):
    # LabelEncoder zmienia nazwy klas, nie zadanie: musi przejść
    przekoduj = "from sklearn.preprocessing import LabelEncoder\ny = pd.Series(LabelEncoder().fit_transform(y))"
    for zmiana in ("", przekoduj):
        wynik = _uruchom(dane, zmiana, protocol)
        assert wynik.returncode == 0, wynik.stderr[-500:]


def test_usuniecie_wierszy_jest_odrzucane(dane):
    wynik = _uruchom(dane, "X, y = X.iloc[:-10], y.iloc[:-10]", "holdout622")
    assert wynik.returncode != 0 and "ZMIANA ZADANIA" in wynik.stderr


def test_bez_straznika_kod_jak_przed_zmiana(dane):
    # bez strażnika kod musi być taki jak przed wprowadzeniem strażnika: strażnik jest jedyną różnicą
    from mlagents.codegen.evaluation_template import strip_task_guard
    kod = _KOD.format(zmiana="")
    z = enforce_evaluation_protocol(kod, protocol="holdout622", split_seed=1,
                                    task_guard={"n_rows": 300, "class_counts": [1, 2]})[0]
    bez = enforce_evaluation_protocol(kod, protocol="holdout622", split_seed=1)[0]
    assert "STRAZNIK" not in bez and strip_task_guard(z) == bez


def test_klasa_na_nie_jest_brakiem(tmp_path):
    pd.DataFrame({"x": range(6), "t": ["NA", "a", "NA", "b", "", "None"]}).to_csv(tmp_path / "d.csv", index=False)
    g = task_guard_from_data(str(tmp_path / "d.csv"), "t")
    assert g == {"n_rows": 5, "class_counts": [1, 1, 1, 2]}


def test_proba_na_probce_nie_odrzuca_przez_straznika(dane):
    # próbne uruchomienie działa na próbce (mniej wierszy): strażnik nie może go odrzucić
    from mlagents.codegen.evaluation_template import strip_task_guard
    from mlagents.utils.smoke_run import smoke_run
    straznik = task_guard_from_data(str(dane / "data.csv"), "t")
    kod = enforce_evaluation_protocol(_KOD.format(zmiana=""), protocol="holdout622", split_seed=1,
                                      task_guard=straznik)[0]
    assert "STRAZNIK ZADANIA" in kod and "STRAZNIK ZADANIA" not in strip_task_guard(kod)
    assert "KONIEC STRAZNIKA" not in strip_task_guard(kod)
    ok, opis = smoke_run(kod, str(dane / "data.csv"), "t")
    assert ok, opis

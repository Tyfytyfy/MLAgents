"""Dopasowanie z etykietami na pelnych danych, poza foldami szablonu."""

from mlagents.codegen.evaluation_template import enforce_evaluation_protocol
from mlagents.utils.fit_leakage import supervised_fit_outside_folds
from mlagents.utils.static_check import check_code


def _skrypt(fe: str, hp: str = "model = LogisticRegression()") -> str:
    kod = f"""# === IMPORTS_START ===
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest
# === IMPORTS_END ===
# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')
X, y = data.drop(columns=['t']), data['t']
# === DATA_LOADING_END ===
# === FEATURE_ENGINEERING_START ===
{fe}
# === FEATURE_ENGINEERING_END ===
# === DATA_SPLITTING_START ===
# === DATA_SPLITTING_END ===
# === HYPERPARAMETERS_START ===
{hp}
# === HYPERPARAMETERS_END ===
# === MODEL_TRAINING_START ===
# === MODEL_TRAINING_END ===
# === PREDICTION_START ===
# === PREDICTION_END ===
"""
    return enforce_evaluation_protocol(kod)[0]


def test_wybor_cech_na_pelnych_danych_to_przeciek():
    kod = _skrypt("X = SelectKBest(k=3).fit_transform(X, y)")
    assert supervised_fit_outside_folds(kod)
    ok, opis = check_code(kod)
    assert not ok and "WYCIEK" in opis


def test_wybor_cech_w_pipelinie_i_cechy_wierszowe_sa_poprawne():
    from sklearn.pipeline import Pipeline  # noqa: F401  (tylko dla czytelnosci przykladu)
    kod = _skrypt("X['r'] = X['a'] / (X['b'] + 1)",
                  "from sklearn.pipeline import Pipeline\n"
                  "model = Pipeline([('s', SelectKBest(k=3)), ('c', LogisticRegression())])")
    assert supervised_fit_outside_folds(kod) == []


def test_metoda_fit_wlasnej_klasy_i_petla_po_foldach_nie_sa_przeciekiem():
    kod = _skrypt("class W:\n    def fit(self, X, y):\n        self.m = LogisticRegression().fit(X, y)\n"
                  "for tr in [[0, 1]]:\n    LogisticRegression().fit(X.iloc[tr], y.iloc[tr])")
    assert supervised_fit_outside_folds(kod) == []


def test_szablon_sam_dopasowuje_w_foldach():
    assert supervised_fit_outside_folds(_skrypt("pass")) == []

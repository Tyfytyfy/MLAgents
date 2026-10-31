"""Stala sekcja waznosci cech: nie moze przerwac wykonania przy zadnym typie `model`."""

import json
import subprocess
import sys

import pytest

from mlagents.codegen.evaluation_template import enforce_evaluation_protocol

SZKIELET = """# === IMPORTS_START ===
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
{imports}
# === IMPORTS_END ===
# === DATA_LOADING_START ===
_Xa, _ya = make_classification(n_samples=120, n_features=5, n_informative=3, n_classes=3,
                               random_state=0)
X = pd.DataFrame(_Xa, columns=[f"c{{i}}" for i in range(5)])
y = pd.Series(_ya)
# === DATA_LOADING_END ===
# === DATA_SPLITTING_START ===
# === DATA_SPLITTING_END ===
# === HYPERPARAMETERS_START ===
{model}
# === HYPERPARAMETERS_END ===
# === MODEL_TRAINING_START ===
# === MODEL_TRAINING_END ===
# === PREDICTION_START ===
# === PREDICTION_END ===
# === FEATURE_IMPORTANCE_START ===
importances = model.named_steps['classifier'].feature_importances_
# === FEATURE_IMPORTANCE_END ===
"""

MODELE = {
    "goly_las": ("from sklearn.ensemble import ExtraTreesClassifier",
                 "model = ExtraTreesClassifier(n_estimators=20, random_state=42)"),
    "pipeline_liniowy": ("from sklearn.pipeline import Pipeline\n"
                         "from sklearn.preprocessing import StandardScaler\n"
                         "from sklearn.linear_model import LogisticRegression",
                         "model = Pipeline([('scaler', StandardScaler()), "
                         "('classifier', LogisticRegression(max_iter=500))])"),
    "strojenie": ("from sklearn.pipeline import Pipeline\n"
                  "from sklearn.ensemble import RandomForestClassifier\n"
                  "from sklearn.model_selection import RandomizedSearchCV",
                  "model = RandomizedSearchCV(Pipeline([('classifier', RandomForestClassifier("
                  "n_estimators=10, random_state=42))]), {'classifier__max_depth': [2, 4]}, "
                  "n_iter=2, cv=2, random_state=42)"),
    "svc_bez_waznosci": ("from sklearn.svm import SVC", "model = SVC()"),
}


@pytest.mark.parametrize("nazwa", sorted(MODELE))
def test_sekcja_waznosci_nie_przerywa(nazwa, tmp_path):
    imports, model = MODELE[nazwa]
    kod, podmienione = enforce_evaluation_protocol(SZKIELET.format(imports=imports, model=model),
                                                   n_splits=3)
    assert "FEATURE_IMPORTANCE" in podmienione
    (tmp_path / "s.py").write_text(kod, encoding="utf-8")
    wynik = subprocess.run([sys.executable, "s.py"], cwd=tmp_path, capture_output=True,
                           text=True, timeout=300)
    assert wynik.returncode == 0, wynik.stderr[-2000:]
    assert "Accuracy:" in wynik.stdout
    fi = json.loads((tmp_path / "feature_importance.json").read_text())
    if nazwa == "svc_bez_waznosci":
        assert fi == {}
    else:
        assert set(fi) <= {f"c{i}" for i in range(5)} and fi


def test_etykiety_tekstowe_z_xgboost(tmp_path):
    # XGBoost odrzuca etykiety tekstowe; szablon koduje je sam, a diagnostyka zostaje po nazwach
    kod = SZKIELET.replace("y = pd.Series(_ya)",
                           "y = pd.Series(np.array(['bus', 'opel', 'van'])[_ya])")
    kod, _ = enforce_evaluation_protocol(
        kod.format(imports="from xgboost import XGBClassifier",
                   model="model = XGBClassifier(n_estimators=10, random_state=42)"), n_splits=3)
    (tmp_path / "s.py").write_text(kod, encoding="utf-8")
    wynik = subprocess.run([sys.executable, "s.py"], cwd=tmp_path, capture_output=True,
                           text=True, timeout=300)
    assert wynik.returncode == 0, wynik.stderr[-2000:]
    linia = next(l for l in wynik.stdout.splitlines() if l.startswith("PER_CLASS_JSON: "))
    assert set(json.loads(linia.split(": ", 1)[1])["recall"]) == {"bus", "opel", "van"}

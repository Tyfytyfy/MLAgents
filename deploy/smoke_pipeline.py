"""Test dymny wykonawcy bez modelu jezykowego: prawdziwy kod w formacie generatora.

Sklada skrypt z sekcjami, jakie pisze generator, narzuca kanoniczny protokol ewaluacji
i uruchamia go przez execute_python_code_with_auto_install - te sama sciezke co petla.
Pipeline'y uzywaja bibliotek, po ktore siega kod generowany (sklearn, imblearn, xgboost,
lightgbm, catboost, optuna), wiec brak ktorejkolwiek wychodzi tutaj, a nie w polowie przebiegu.

Uzycie: python deploy/smoke_pipeline.py [--dataset cc18/vehicle]
"""

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mlagents.agents.code_execution_agent import execute_python_code_with_auto_install  # noqa: E402
from mlagents.codegen.evaluation_template import enforce_evaluation_protocol  # noqa: E402

SZABLON = """import pandas as pd
import numpy as np
{importy}

data = pd.read_csv("data.csv")

# === FEATURE_ENGINEERING_START ===
X = data.drop(columns=["{cel}"])
y = data["{cel}"].astype("category").cat.codes
X = pd.get_dummies(X)
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# === DATA_SPLITTING_END ===

# === ALGORITHM_SELECTION_START ===
{model}
# === ALGORITHM_SELECTION_END ===

# === MODEL_TRAINING_START ===
# === MODEL_TRAINING_END ===

# === PREDICTION_START ===
# === PREDICTION_END ===
"""

# nazwa -> (importy, definicja niewytrenowanego `model`)
PIPELINE = {
    "sklearn": ("from sklearn.pipeline import make_pipeline\n"
                "from sklearn.preprocessing import StandardScaler\n"
                "from sklearn.linear_model import LogisticRegression",
                "model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))"),
    "imblearn+xgboost": ("from imblearn.pipeline import make_pipeline\n"
                         "from imblearn.over_sampling import SMOTE\n"
                         "from xgboost import XGBClassifier",
                         "model = make_pipeline(SMOTE(random_state=0), "
                         "XGBClassifier(n_estimators=50, n_jobs=1, random_state=0))"),
    "lightgbm": ("from lightgbm import LGBMClassifier",
                 "model = LGBMClassifier(n_estimators=50, n_jobs=1, verbose=-1, random_state=0)"),
    "catboost": ("from catboost import CatBoostClassifier",
                 "model = CatBoostClassifier(iterations=50, thread_count=1, verbose=0, "
                 "random_seed=0, allow_writing_files=False)"),
    "optuna": ("import optuna\nfrom sklearn.ensemble import RandomForestClassifier\n"
               "optuna.logging.set_verbosity(optuna.logging.WARNING)",
               "model = RandomForestClassifier(n_estimators=50, n_jobs=1, random_state=0)"),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cc18/vehicle")
    args = ap.parse_args(argv)
    katalog = ROOT / "data" / "suites" / args.dataset
    cfg = yaml.safe_load((katalog / "config.yaml").read_text(encoding="utf-8"))
    csv = str(katalog / cfg["dataset_path"])

    bledy = 0
    for nazwa, (importy, model) in PIPELINE.items():
        kod, podmienione = enforce_evaluation_protocol(
            SZABLON.format(importy=importy, cel=cfg["target_column"], model=model))
        assert "PREDICTION" in podmienione, "protokol nie zostal narzucony"
        wynik = execute_python_code_with_auto_install(kod, csv, budzet_sekund=600)
        acc = (wynik.get("metrics") or {}).get("accuracy")
        if wynik["status"] == "success" and acc is not None and 0.0 < acc <= 1.0:
            print(f"OK     {nazwa:18} accuracy={acc:.4f}")
        else:
            print(f"BLAD   {nazwa:18} {wynik['status']}: {(wynik.get('error') or '')[-400:]}")
            bledy += 1
    return 1 if bledy else 0


if __name__ == "__main__":
    sys.exit(main())

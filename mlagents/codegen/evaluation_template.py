"""Kanoniczny protokół ewaluacji wstrzykiwany do każdego wygenerowanego skryptu.

Motywacja: w przebiegu 20260828_212631 tylko 36% ze 116 wygenerowanych plików raportowało
liczbę nieobciążoną. Pozostałe albo wykonywały walidację krzyżową po pełnym zbiorze po
wcześniejszym podziale (30%), albo raportowały wynik z tych samych danych, na których
dobrano hiperparametry (33%). W jednym przebiegu współistniały trzy protokoły, a pętla
poprawy liczyła nagrody z różnic między nimi.

Dokładanie kolejnych reguł do promptu nie rozwiązuje problemu, bo każdy przebieg ujawnia
nowy wariant tej samej usterki. Zamiast wykrywać błędy po fakcie, ten moduł czyni je
niewyrażalnymi: model musi zostać dostarczony jako NIEWYTRENOWANY obiekt, a cały protokół
walidacji jest renderowany deterministycznie i identycznie w każdej iteracji.

Kontrakt z generatorem kodu:
  - sekcja FEATURE_ENGINEERING wytwarza `X` (DataFrame) i `y`
  - sekcje SCALING / ALGORITHM_SELECTION / HYPERPARAMETERS wytwarzają `model` —
    niewytrenowany estymator albo Pipeline zawierający CAŁE przetwarzanie wstępne
  - sekcje DATA_SPLITTING, MODEL_TRAINING i PREDICTION są nadpisywane przez ten moduł
"""

import re

N_SPLITS = 10
RANDOM_SEED = 42

# Sekcje odbierane generatorowi — ich treść jest zawsze zastępowana.
MANAGED_SECTIONS = ("DATA_SPLITTING", "MODEL_TRAINING", "PREDICTION")

DATA_SPLITTING_BODY = """# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
"""

MODEL_TRAINING_BODY = """# Training happens inside each fold of the fixed protocol below.
"""

CANONICAL_PROTOCOL_MARKER = "FIXED EVALUATION PROTOCOL"

PREDICTION_BODY = """# --- FIXED EVALUATION PROTOCOL - generated, not written by the model ---
# `model` must be an UNFITTED estimator or Pipeline carrying all preprocessing.
# It is cloned and refitted from scratch in every fold, so any scaling, resampling
# or feature selection it contains sees only that fold's training rows.
from sklearn.base import clone as _clone
from sklearn.model_selection import StratifiedKFold as _StratifiedKFold
import json as _json
from sklearn.metrics import (
    confusion_matrix as _confusion_matrix,
    accuracy_score as _accuracy_score,
    precision_score as _precision_score,
    recall_score as _recall_score,
    f1_score as _f1_score,
    roc_auc_score as _roc_auc_score,
)
import numpy as _np
import pandas as _pd

_cv = _StratifiedKFold(n_splits={n_splits}, shuffle=True, random_state={seed})
_fold_scores = []
_true_parts, _pred_parts, _idx_parts = [], [], []

for _fold, (_tr, _te) in enumerate(_cv.split(X, y), 1):
    _X_tr = X.iloc[_tr] if hasattr(X, "iloc") else X[_tr]
    _X_te = X.iloc[_te] if hasattr(X, "iloc") else X[_te]
    _y_tr = y.iloc[_tr] if hasattr(y, "iloc") else y[_tr]
    _y_te = y.iloc[_te] if hasattr(y, "iloc") else y[_te]

    _est = _clone(model)
    _est.fit(_X_tr, _y_tr)
    _pred = _est.predict(_X_te)

    _acc = _accuracy_score(_y_te, _pred)
    _prec = _precision_score(_y_te, _pred, average="weighted", zero_division=0)
    _rec = _recall_score(_y_te, _pred, average="weighted", zero_division=0)
    _f1 = _f1_score(_y_te, _pred, average="weighted", zero_division=0)
    try:
        _proba = _est.predict_proba(_X_te)
        if _proba.shape[1] == 2:
            _auc = _roc_auc_score(_y_te, _proba[:, 1])
        else:
            _auc = _roc_auc_score(_y_te, _proba, multi_class="ovr", average="weighted")
    except Exception:
        _auc = 0.0

    _fold_scores.append((_acc, _prec, _rec, _f1, _auc))
    _true_parts.append(_np.asarray(_y_te))
    _pred_parts.append(_np.asarray(_pred))
    _idx_parts.append(_np.asarray(_te))
    print(f"Fold {{_fold}} Accuracy: {{_acc}}")
    print(f"Fold {{_fold}} Precision: {{_prec}}")
    print(f"Fold {{_fold}} Recall: {{_rec}}")
    print(f"Fold {{_fold}} F1 Score: {{_f1}}")
    print(f"Fold {{_fold}} ROC AUC: {{_auc}}")

_means = _np.array(_fold_scores).mean(axis=0)
print(f"Accuracy: {{_means[0]}}")
print(f"Precision: {{_means[1]}}")
print(f"Recall: {{_means[2]}}")
print(f"F1 Score: {{_means[3]}}")
print(f"ROC AUC: {{_means[4]}}")
print(f"Fold std: {{_np.array(_fold_scores)[:, 0].std()}}")

# Diagnostyka per klasa. Srednia wazona nie mowi, KTORE klasy zawodza - przy dziesieciu
# klasach "0,72" nie niesie zadnej wskazowki, a "klasa 2: recall 0,38, mylona z 3"
# wskazuje, co poprawiac. Format JSON, zeby generyczny parser metryk go nie przechwycil.
_all_true = _np.concatenate(_true_parts)
_all_pred = _np.concatenate(_pred_parts)
_labels = sorted(set(_all_true.tolist()))
_rec_pc = _recall_score(_all_true, _all_pred, labels=_labels, average=None, zero_division=0)
print("PER_CLASS_JSON: " + _json.dumps({{
    "recall": {{str(_l): round(float(_r), 4) for _l, _r in zip(_labels, _rec_pc)}},
    "support": {{str(_l): int((_all_true == _l).sum()) for _l in _labels}},
}}))

_cm = _confusion_matrix(_all_true, _all_pred, labels=_labels)
_conf = [[str(_a), str(_b), int(_cm[_i][_j])]
         for _i, _a in enumerate(_labels) for _j, _b in enumerate(_labels)
         if _i != _j and _cm[_i][_j] > 0]
_conf.sort(key=lambda _r: -_r[2])
print("CONFUSION_JSON: " + _json.dumps(_conf[:5]))

# Predykcje poza foldem na dysk: kazdy wiersz oceniony przez model, ktory go nie widzial.
# To surowiec do analizy bledow przez agenta (inspect_errors / query_data) - bez tego
# agent zna tylko liczbe pomylek, nie wiersze, ktore je tworza.
try:
    _oof = _pd.DataFrame({{"row": _np.concatenate(_idx_parts),
                          "y_true": _all_true, "y_pred": _all_pred}}).sort_values("row")
    _oof.to_csv("oof_predictions.csv", index=False)
except Exception as _exc:
    print(f"OOF not saved: {{_exc}}")
"""


def _section_pattern(name: str) -> re.Pattern:
    return re.compile(
        rf"(^[ \t]*#\s*===\s*{name}_START\s*===[ \t]*\n)(.*?)(^[ \t]*#\s*===\s*{name}_END\s*===)",
        re.DOTALL | re.MULTILINE,
    )


def canonical_bodies(n_splits: int = N_SPLITS, seed: int = RANDOM_SEED) -> dict[str, str]:
    return {
        "DATA_SPLITTING": DATA_SPLITTING_BODY,
        "MODEL_TRAINING": MODEL_TRAINING_BODY,
        "PREDICTION": PREDICTION_BODY.format(n_splits=n_splits, seed=seed),
    }


def enforce_evaluation_protocol(code: str, n_splits: int = N_SPLITS,
                                seed: int = RANDOM_SEED) -> tuple[str, list[str]]:
    """Zastępuje sekcje ewaluacyjne treścią kanoniczną.

    Zwraca (kod_po_podmianie, lista_podmienionych_sekcji). Sekcje nieobecne w kodzie
    są zgłaszane jako brakujące przez `missing_sections`.
    """
    replaced = []
    for name, body in canonical_bodies(n_splits, seed).items():
        pattern = _section_pattern(name)
        if not pattern.search(code):
            continue
        code = pattern.sub(lambda m: m.group(1) + body + m.group(3), code, count=1)
        replaced.append(name)
    return code, replaced


def missing_sections(code: str) -> list[str]:
    return [n for n in MANAGED_SECTIONS if not _section_pattern(n).search(code)]


def model_variable_defined(code: str) -> bool:
    """Czy kod definiuje `model` — obiekt, który protokół sklonuje i wytrenuje."""
    return bool(re.search(r"^\s*model\s*=(?!=)", code, re.MULTILINE))

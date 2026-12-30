# === IMPORTS_START ===
import random
import numpy as np
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

import pandas as pd
import json
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# Separate features and target
y = data['class']
X = data.drop(columns=['class'])

# Drop metadata columns if they exist (safe drop)
X = X.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')

# Encode target variable
le = LabelEncoder()
y = le.fit_transform(y)
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Identify numerical columns
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()

# --- Derived Features based on Zernike Moment Domain Knowledge ---
# Zernike moments are ordered by radial and azimuthal frequency.
# Low-order moments (att1-att10) capture global shape (size, orientation, basic topology).
# High-order moments (att30-att47) capture fine details (edges, loops, holes).
# The key confusion in this dataset is between digits with similar global shapes but different topologies (e.g., 1 vs 7, 6 vs 9, 0 vs 8).

# 1. Global vs Local Complexity Ratio
# High-order moments represent fine details (edges, loops). Low-order represent bulk shape.
# A high ratio suggests a complex shape with many edges (e.g., 8, 3) vs simple (1, 7).
X['local_to_global_complexity'] = (X['att30'] + X['att31'] + X['att32']) / (X['att1'] + X['att2'] + X['att3'] + 1e-8)

# 2. Topological Holes Indicator (Proxy)
# Digits with holes (0, 4, 6, 8, 9) have different moment distributions than open digits (1, 2, 3, 5, 7).
# Middle-order moments often correlate with curvature and enclosure.
# We use a difference between mid-range and low-range to detect 'enclosure' without blind ratios.
X['enclosure_proxy'] = (X['att15'] + X['att16']) - (X['att5'] + X['att6'])

# 3. Asymmetry / Orientation Stability
# Zernike moments are rotation invariant in magnitude, but specific combinations can hint at structural asymmetry.
# Digits like 1 and 7 are highly asymmetric vertically/horizontally compared to 0 or 8.
# Ratio of specific odd-order moments to even-order ones.
X['asymmetry_ratio'] = (X['att7'] + X['att9']) / (X['att6'] + X['att8'] + 1e-8)

# 4. Fine Detail Energy
# High-frequency Zernike moments (att40+) capture very fine texture/edges.
# Digits with thin strokes (1, 7) or complex curves (3, 5) will have different energy here.
X['fine_detail_energy'] = X['att40'] + X['att41'] + X['att42']

# 5. Shape Regularity (Order 1 vs Order 2+)
# att1 is the mean (DC component). Higher orders are deviations from the mean.
# A low ratio indicates a very smooth, regular shape (like 0 or 8).
# A high ratio indicates a jagged or irregular shape.
X['shape_regularity'] = X['att1'] / (X['att2'] + X['att3'] + 1e-8)

# 6. Diagonal vs Vertical Structure Proxy
# While Zernike is rotation invariant, the distribution of energy across different azimuthal frequencies
# can hint at stroke directionality if we assume a standardized input orientation (common in OCR).
# However, since it's invariant, we look at the *balance* of energy.
# Digits like 1 and 7 have strong vertical components. 0 and 8 are circular.
# We use a ratio of specific mid-frequency moments that often align with vertical/horizontal axes in standard Zernike ordering.
X['vertical_structure_proxy'] = X['att12'] / (X['att11'] + 1e-8)

# 7. Loop Presence Indicator (Heuristic)
# Digits with loops (0, 4, 6, 8, 9) tend to have higher energy in certain mid-range moments compared to open digits.
# This is a heuristic difference between a 'loop-heavy' set and 'open' set.
X['loop_indicator_heuristic'] = (X['att20'] + X['att21']) / (X['att10'] + X['att11'] + 1e-8)

# 8. Stroke Width Proxy (Inverse of High-Freq Energy)
# Thin strokes (1, 7) have high spatial frequency content. Thick strokes (0, 8) are lower frequency.
X['stroke_width_proxy'] = 1.0 / (X['att35'] + X['att36'] + 1e-8)

# 9. Complexity Gradient
# How quickly the energy decays from low to high orders.
# Fast decay = simple shape. Slow decay = complex shape.
X['complexity_gradient'] = (X['att5'] + X['att6']) / (X['att25'] + X['att26'] + 1e-8)

# 10. Top-Down Structural Balance
# Balancing the 'head' (upper moments) vs 'tail' (lower moments) in the moment spectrum.
X['top_down_balance'] = (X['att1'] + X['att2'] + X['att3']) / (X['att45'] + X['att46'] + X['att47'] + 1e-8)
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling must be a STEP of the pipeline assigned to `model`, never a standalone
# fit_transform on X. Put the comment here and the step in ALGORITHM_SELECTION.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.linear_model import LogisticRegression
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
model = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(max_iter=1000, C=1.0, solver='lbfgs', multi_class='auto', n_jobs=-1, random_state=42))
])
# === HYPERPARAMETERS_END ===

# === MODEL_TRAINING_START ===
# Training happens inside each fold of the fixed protocol below.
# === MODEL_TRAINING_END ===

# === PREDICTION_START ===
# --- FIXED EVALUATION PROTOCOL - generated, not written by the model ---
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
# --- STRAZNIK ZADANIA - generated, not written by the model ---
_guard_counts = sorted(_pd.Series(_np.asarray(y)).astype(str).value_counts().tolist())
if len(y) != 1600 or _guard_counts != [153, 156, 157, 157, 158, 159, 161, 164, 165, 170]:
    raise RuntimeError(
        "ZMIANA ZADANIA: po wczytaniu danych jest " + str(len(y)) + " wierszy i liczności klas "
        + str(_guard_counts) + ", a dane wejściowe mają 1600 wierszy i liczności [153, 156, 157, 157, 158, 159, 161, 164, 165, 170]. "
        "Nie usuwaj, nie podpróbkowuj ani nie dodawaj wierszy (braki uzupełniaj w Pipeline, "
        "resampling tylko wewnątrz Pipeline z imblearn, przy limicie czasu tańszy estymator) "
        "i nie łącz ani nie odrzucaj klas: ocena musi dotyczyć całego zadania.")
# --- KONIEC STRAZNIKA ---

# Etykiety tekstowe kodujemy raz, tutaj. XGBoost i LightGBM odrzucaja 'bus'/'van'
# (qwen na vehicle, 31.10.2026), a model jezykowy nie zawsze o tym pamieta. Nazwy
# klas wracaja w diagnostyce przez _lab, wiec prompt dalej widzi 'saab', nie '2'.
_le = None
if not _pd.api.types.is_numeric_dtype(_pd.Series(_np.asarray(y))):
    from sklearn.preprocessing import LabelEncoder as _LabelEncoder
    _le = _LabelEncoder().fit(_np.asarray(y).astype(str))
    y = _pd.Series(_le.transform(_np.asarray(y).astype(str)), index=getattr(y, "index", None))
_lab = (lambda _v: str(_le.classes_[int(_v)])) if _le is not None else str

_cv = _StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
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
    print(f"Fold {_fold} Accuracy: {_acc}")
    print(f"Fold {_fold} Precision: {_prec}")
    print(f"Fold {_fold} Recall: {_rec}")
    print(f"Fold {_fold} F1 Score: {_f1}")
    print(f"Fold {_fold} ROC AUC: {_auc}")

_means = _np.array(_fold_scores).mean(axis=0)
print(f"Accuracy: {_means[0]}")
print(f"Precision: {_means[1]}")
print(f"Recall: {_means[2]}")
print(f"F1 Score: {_means[3]}")
print(f"ROC AUC: {_means[4]}")
print(f"Fold std: {_np.array(_fold_scores)[:, 0].std()}")

# Diagnostyka per klasa. Srednia wazona nie mowi, KTORE klasy zawodza - przy dziesieciu
# klasach "0,72" nie niesie zadnej wskazowki, a "klasa 2: recall 0,38, mylona z 3"
# wskazuje, co poprawiac. Format JSON, zeby generyczny parser metryk go nie przechwycil.
_all_true = _np.concatenate(_true_parts)
_all_pred = _np.concatenate(_pred_parts)
_labels = sorted(set(_all_true.tolist()))
_rec_pc = _recall_score(_all_true, _all_pred, labels=_labels, average=None, zero_division=0)
print("PER_CLASS_JSON: " + _json.dumps({
    "recall": {_lab(_l): round(float(_r), 4) for _l, _r in zip(_labels, _rec_pc)},
    "support": {_lab(_l): int((_all_true == _l).sum()) for _l in _labels},
}))

_cm = _confusion_matrix(_all_true, _all_pred, labels=_labels)
_conf = [[_lab(_a), _lab(_b), int(_cm[_i][_j])]
         for _i, _a in enumerate(_labels) for _j, _b in enumerate(_labels)
         if _i != _j and _cm[_i][_j] > 0]
_conf.sort(key=lambda _r: -_r[2])
print("CONFUSION_JSON: " + _json.dumps(_conf[:5]))

# Predykcje poza foldem na dysk: kazdy wiersz oceniony przez model, ktory go nie widzial.
# To surowiec do analizy bledow przez agenta (inspect_errors / query_data) - bez tego
# agent zna tylko liczbe pomylek, nie wiersze, ktore je tworza.
try:
    _oof = _pd.DataFrame({"row": _np.concatenate(_idx_parts),
                          "y_true": _all_true if _le is None else _le.classes_[_all_true.astype(int)],
                          "y_pred": _all_pred if _le is None else _le.classes_[_all_pred.astype(int)]}).sort_values("row")
    _oof.to_csv("oof_predictions.csv", index=False)
except Exception as _exc:
    print(f"OOF not saved: {_exc}")
# === PREDICTION_END ===

# === FEATURE_IMPORTANCE_START ===
# --- FEATURE IMPORTANCE - generated, not written by the model ---
try:
    _fi_est = _est
    _fi_est = getattr(_fi_est, "best_estimator_", _fi_est)
    if hasattr(_fi_est, "steps"):
        _fi_est = _fi_est.steps[-1][1]
    _fi_est = getattr(_fi_est, "best_estimator_", _fi_est)
    if hasattr(_fi_est, "feature_importances_"):
        _fi_vals = _np.asarray(_fi_est.feature_importances_, dtype=float)
    elif hasattr(_fi_est, "coef_"):
        _fi_vals = _np.abs(_np.atleast_2d(_np.asarray(_fi_est.coef_, dtype=float))).mean(axis=0)
    else:
        _fi_vals = None
    _fi_names = list(X.columns) if hasattr(X, "columns") else []
    if _fi_vals is not None and len(_fi_names) != len(_fi_vals):
        _fi_names = [f"f{_i}" for _i in range(len(_fi_vals))]
    _fi = ({} if _fi_vals is None else
           {str(_n): float(_v) for _n, _v in sorted(zip(_fi_names, _fi_vals), key=lambda _p: -_p[1])[:30]})
except Exception as _exc:
    print(f"Feature importance not computed: {_exc}")
    _fi = {}
with open("feature_importance.json", "w") as _f:
    _json.dump(_fi, _f)
# === FEATURE_IMPORTANCE_END ===
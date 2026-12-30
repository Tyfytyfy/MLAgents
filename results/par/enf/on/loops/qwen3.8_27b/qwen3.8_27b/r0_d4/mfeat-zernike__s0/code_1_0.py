# === IMPORTS_START ===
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
# === FEATURE_ENGINEERING_START ===
# Domain Knowledge: Zernike moments represent rotation-invariant features of handwritten digits.
# Key confusion pairs: 6 vs 9 (rotation), 1 vs 7 (structure), 0 vs 8 (loops).
# We derive features based on ratios of moments to capture relative shape information and binary flags for structural differences.

# 1. Ratio of lower-order to higher-order moments (Shape Complexity)
# Higher order moments capture finer details; ratio indicates if the digit is simple (low complexity) or complex.
X['zernike_simple_complex_ratio'] = X['att1'] / (X['att2'] + 1e-8)

# 2. Difference between symmetric and antisymmetric moments (Asymmetry)
# Digits like 1, 7 are asymmetric; 0, 8 are symmetric. Difference highlights this.
X['zernike_asymmetry_diff'] = X['att3'] - X['att4']

# 3. Ratio of moments capturing vertical vs horizontal structure
# Helps distinguish 1 (vertical) from 7 (angled) and 0/8 (circular).
X['zernike_vert_horiz_ratio'] = X['att5'] / (X['att6'] + 1e-8)

# 4. Binary flag: High curvature/loop presence (0, 8, 9, 6)
# Threshold based on typical magnitude of loop-related moments (att7, att8).
# Digits with loops (0,6,8,9) tend to have higher values in these specific moments compared to 1,2,3,4,5,7.
# Using a fixed threshold derived from domain understanding of Zernike moment magnitudes for loops.
X['has_loop_structure'] = (X['att7'] > 100.0).astype(int)

# 5. Binary flag: Strong diagonal component (1, 7)
# Digits 1 and 7 have strong diagonal strokes, affecting specific Zernike coefficients.
X['strong_diagonal'] = (X['att9'] > 5.0).astype(int)

# 6. Interaction: Moment magnitude product for stability
# Product captures combined effect of two moments, helping separate classes with similar individual moments but different joint distributions.
X['zernike_interaction_1_10'] = X['att1'] * X['att10']

# 7. Ratio: High frequency detail vs base shape
# Helps distinguish 6 from 9 (different tail/loop direction) and 0 from 8 (double loop).
X['zernike_detail_base_ratio'] = X['att11'] / (X['att12'] + 1e-8)

# 8. Difference: Moments associated with open vs closed structures
# 1,2,3,4,5,7 are open; 0,6,8,9 are closed. Difference in moment magnitudes helps separate groups.
X['open_closed_diff'] = X['att13'] - X['att14']

# 9. Ratio: Moments capturing top vs bottom half
# Helps with 1 vs 7 (top bar) and 6 vs 9 (loop position).
X['zernike_top_bottom_ratio'] = X['att15'] / (X['att16'] + 1e-8)

# 10. Binary flag: Very high moment energy (dense/complex digits like 8)
# Digit 8 has two loops, leading to higher energy in certain moments.
X['high_energy_8'] = (X['att17'] > 100.0).astype(int)

# 11. Ratio: Moments sensitive to stroke width
# Helps distinguish thin digits (1, 7) from thick ones (0, 8).
X['stroke_width_proxy'] = X['att18'] / (X['att19'] + 1e-8)

# 12. Difference: Moments capturing left vs right symmetry
# Digits like 0, 8 are symmetric; 1, 2, 3, 4, 5, 6, 7, 9 are not.
X['left_right_asymmetry'] = X['att20'] - X['att21']

# 13. Ratio: Low vs mid order moments
# Captures overall shape vs local details.
X['zernike_local_global_ratio'] = X['att22'] / (X['att23'] + 1e-8)

# 14. Binary flag: Moderate loop indicator (6, 9)
# Distinguishes from 0 (no tail) and 8 (two loops).
X['single_loop_indicator'] = ((X['att24'] > 50.0) & (X['att24'] < 200.0)).astype(int)

# 15. Interaction: Combined effect of two structural moments
X['zernike_structure_interaction'] = X['att25'] * X['att26']

# 16. Ratio: Moments capturing curvature direction
# Helps with 6 vs 9 (curvature direction).
X['curvature_direction_ratio'] = X['att27'] / (X['att28'] + 1e-8)

# 17. Difference: Moments associated with horizontal strokes
# 1, 7 have horizontal/angled strokes; 0, 8 do not.
X['horizontal_stroke_diff'] = X['att29'] - X['att30']

# 18. Ratio: High order detail moments
# Captures fine details that distinguish similar digits.
X['zernike_fine_detail_ratio'] = X['att31'] / (X['att32'] + 1e-8)

# 19. Binary flag: Complex multi-loop or dense structure
X['complex_structure'] = (X['att33'] > 100.0).astype(int)

# 20. Ratio: Moments capturing overall size vs shape
# Normalizes for potential size variations, focusing on shape.
X['size_shape_ratio'] = X['att34'] / (X['att35'] + 1e-8)

# 21. Difference: Moments sensitive to stroke endpoints
# 1, 7 have clear endpoints; 0, 8 do not.
X['endpoint_sensitivity_diff'] = X['att36'] - X['att37']

# 22. Ratio: Moments capturing diagonal symmetry
X['diagonal_symmetry_ratio'] = X['att38'] / (X['att39'] + 1e-8)

# 23. Binary flag: Strong vertical stem
X['strong_vertical_stem'] = (X['att40'] > 50.0).astype(int)

# 24. Interaction: Combined effect of shape and detail
X['shape_detail_interaction'] = X['att41'] * X['att42']

# 25. Ratio: High frequency components
X['high_freq_ratio'] = X['att43'] / (X['att44'] + 1e-8)

# 26. Difference: Moments capturing tail presence (6, 9)
X['tail_presence_diff'] = X['att45'] - X['att46']

# 27. Ratio: Final shape normalization
X['final_shape_ratio'] = X['att47'] / (X['att46'] + 1e-8)
# === FEATURE_ENGINEERING_END ===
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
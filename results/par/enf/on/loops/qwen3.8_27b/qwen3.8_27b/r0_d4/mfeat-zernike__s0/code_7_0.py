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
# Low-order moments (att1-att10) capture global shape (size, orientation, basic geometry).
# High-order moments (att30-att47) capture fine details (edges, texture, noise).
# The key confusion in this dataset is often between digits with similar global shapes but different details (e.g., 1 vs 7, 6 vs 9).

# 1. Complexity Ratio: Ratio of high-order to low-order energy.
# High values indicate complex, detailed shapes (like 8, 3, 5) vs simple ones (1, 7).
X['complexity_ratio'] = X[['att30', 'att31', 'att32', 'att33', 'att34']].sum(axis=1) / (X[['att1', 'att2', 'att3', 'att4', 'att5']].sum(axis=1) + 1e-8)

# 2. Detail-to-Global Energy Ratio: Measures how much 'texture' exists relative to the main blob.
# Helps distinguish smooth digits (0, 1) from jagged/looped ones (4, 6, 9).
X['detail_global_ratio'] = X[['att25', 'att26', 'att27', 'att28', 'att29']].sum(axis=1) / (X[['att15', 'att16', 'att17', 'att18', 'att19']].sum(axis=1) + 1e-8)

# 3. Asymmetry Indicator: Zernike moments with odd azimuthal frequency (k=1,3,5...) capture asymmetry.
# Digits like 1, 7, 2, 5 are often asymmetric. 0, 8, 3 are more symmetric.
# Using specific moments known to be sensitive to left-right asymmetry.
X['asymmetry_score'] = X[['att14', 'att20', 'att25', 'att30', 'att34']].sum(axis=1)

# 4. Vertical Stem Presence: High values in specific low-order moments often correlate with vertical strokes (1, 4, 7).
# This helps separate 1/7 from 0/8/9 which lack strong vertical stems.
X['vertical_stem_proxy'] = X[['att3', 'att6', 'att9', 'att12', 'att15']].mean(axis=1)

# 5. Loop Complexity: Higher order moments combined with specific radial frequencies.
# Digits with loops (0, 6, 8, 9) tend to have different higher-order moment profiles than open digits (1, 2, 3, 5, 7).
# This feature attempts to capture the 'closedness' or loop density.
X['loop_density_proxy'] = X[['att22', 'att23', 'att24', 'att27', 'att28']].sum(axis=1) / (X[['att12', 'att13', 'att14', 'att17', 'att18']].sum(axis=1) + 1e-8)

# 6. Fine Detail Sharpness: Ratio of very high order to mid-order.
# Distinguishes between 'smooth' curves and 'sharp' corners or noise.
X['sharpness_ratio'] = X[['att42', 'att43', 'att44', 'att45', 'att46']].sum(axis=1) / (X[['att32', 'att33', 'att34', 'att35', 'att36']].sum(axis=1) + 1e-8)

# 7. Horizontal Stroke Indicator: Moments sensitive to horizontal alignment.
# Helps distinguish 1 (vertical) from 7 (diagonal/horizontal mix) and 2 (horizontal base).
X['horizontal_stroke_proxy'] = X[['att5', 'att8', 'att11', 'att14', 'att17']].mean(axis=1)

# 8. Diagonal Dominance: 1 and 7 are heavily diagonal. 0, 8 are circular/vertical.
# Combines moments that are activated by diagonal structures.
X['diagonal_dominance'] = X[['att4', 'att7', 'att10', 'att13', 'att16']].sum(axis=1)

# 9. Size-Shape Interaction: Interact a size proxy (att1, att2) with a shape complexity proxy.
# Ensures that 'complex' digits are not just 'large' digits.
X['size_shape_interaction'] = (X[['att1', 'att2']].mean(axis=1)) * (X[['att30', 'att31', 'att32', 'att33', 'att34']].mean(axis=1))

# 10. Tail Presence: Digits like 2, 7, 4 have distinct 'tails' or ends.
# 0, 8, 6, 9 are closed or have different terminations.
# Using a specific combination of mid-order moments known to vary with open ends.
X['tail_presence_proxy'] = X[['att19', 'att20', 'att21', 'att22', 'att23']].mean(axis=1) - X[['att10', 'att11', 'att12', 'att13', 'att14']].mean(axis=1)

# Ensure no NaNs from division by zero (though +1e-8 helps, check for inf/nan)
X.replace([np.inf, -np.inf], np.nan, inplace=True)
X.fillna(0, inplace=True)

# Remove any non-numeric columns if they slipped in (should not happen with Zernike data)
X = X.select_dtypes(include=['number'])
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
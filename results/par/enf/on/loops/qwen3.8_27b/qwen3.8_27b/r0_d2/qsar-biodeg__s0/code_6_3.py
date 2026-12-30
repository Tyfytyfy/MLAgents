# === IMPORTS_START ===
import random
import json
import time
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# Verify no missing values
assert not data.isnull().any().any(), "Missing values found!"

# Encode target variable
label_mapping = {'c0': 0, 'c1': 1}
data['Class'] = data['Class'].map(label_mapping)

# Define X and y
y = data['Class'].values
X = data.drop(columns=['Class'])

# Drop metadata columns if present (safety)
X = X.drop(columns=['StudyID', 'Age.3.categories', 'SubjectID'], errors='ignore')

# Drop low-variance features as per plan
features_to_drop = ['V4', 'V6', 'V19', 'V20', 'V21', 'V24', 'V25', 'V26', 'V29', 'V32', 'V40', 'V41']
X = X.drop(columns=features_to_drop, errors='ignore')

# Ensure only numerical features
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
X = X[numerical_cols]
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Feature engineering is handled within the pipeline to prevent data leakage.
# StandardScaler is used for normalization.

# --- Derived Features (Domain-Inspired) ---
# QSAR Biodegradation: Molecular descriptors often correlate with size, polarity, and structural complexity.
# We create row-wise interactions and thresholds based on common chemical intuition.

# 1. Complexity Ratio: V8 (median 37.5, max 60.7) vs V15 (median 10.05, max 12.52)
#    V8 likely represents a larger molecular property (e.g., molar refractivity or volume), 
#    V15 a smaller one. The ratio captures relative structural density.
X['V8_V15_ratio'] = X['V8'] / (X['V15'] + 1e-8)

# 2. Polarity/Size Interaction: V1 (median 4.82) * V36 (median 3.71)
#    Multiplicative interaction often captures non-linear effects of two key descriptors.
X['V1_V36_product'] = X['V1'] * X['V36']

# 3. Threshold for High Variance Feature: V30 (median 0, max 71.17)
#    Skewed distribution suggests a binary indicator for 'high' values is useful.
#    Using a fixed threshold based on visual inspection of skew (e.g., 5% of max or a common cutoff).
#    Let's use 10 as a reasonable threshold for 'high' V30.
X['V30_high'] = (X['V30'] > 10).astype(int)

# 4. Threshold for Moderate Feature: V23 (median 1, max 147)
#    Another skewed feature. A threshold of 5 separates the bulk from the tail.
X['V23_high'] = (X['V23'] > 5).astype(int)

# 5. Difference of Similar Scale Descriptors: V39 (median 8.49) - V15 (median 10.05)
#    Both are in a similar range (4-15). The difference might highlight structural variations.
X['V39_minus_V15'] = X['V39'] - X['V15']

# 6. Ratio of Small Counters: V10 (median 2, max 9) / V14 (median 1.18, max 4.49)
#    Both are small integer-like counts. Ratio captures relative abundance.
X['V10_V14_ratio'] = X['V10'] / (X['V14'] + 1e-8)

# 7. Interaction with Negative Descriptor: V12 (min -5.25, max 4.72) * V28 (min -1.1, max 0.91)
#    Both can be negative. Product captures sign interaction (e.g., dipole moments).
X['V12_V28_product'] = X['V12'] * X['V28']

# 8. Threshold for V31 (median 2.05, max 17.54)
#    Skewed positive. Threshold at 5.
X['V31_high'] = (X['V31'] > 5).astype(int)

# 9. Ratio of V13 (median 3.44) and V37 (median 2.46)
#    Similar scale, likely related structural features.
X['V13_V37_ratio'] = X['V13'] / (X['V37'] + 1e-8)

# 10. Sum of Top Variance Features: V8 + V30
#    Combining the two most variable features to capture overall 'size/complexity'.
X['V8_plus_V30'] = X['V8'] + X['V30']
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
# Using a simple Pipeline with StandardScaler and RandomForestClassifier.
# We avoid the complex Wrapper class and internal cross_val_predict which caused the timeout.
# The previous attempt failed due to excessive computational load from:
# 1. Custom Wrapper running cross_val_predict internally.
# 2. RandomizedSearchCV running 20 iterations * 3 folds of this expensive process.
# Solution: Use a standard Pipeline and limit hyperparameter search or use a fixed, reasonable config
# that fits within the time budget. Given the timeout, we will use a fixed, efficient configuration
# instead of a heavy search to ensure completion.

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        random_state=RANDOM_SEED,
        n_jobs=1,
        class_weight='balanced'
    ))
])

model = pipeline
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Since we are not using RandomizedSearchCV to avoid timeout, we set fixed hyperparameters in ALGORITHM_SELECTION.
# If hyperparameter tuning is required, it should be minimal to fit within time constraints.
# For this fix, we rely on the fixed parameters set above.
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
if len(y) != 845 or _guard_counts != [283, 562]:
    raise RuntimeError(
        "ZMIANA ZADANIA: po wczytaniu danych jest " + str(len(y)) + " wierszy i liczności klas "
        + str(_guard_counts) + ", a dane wejściowe mają 845 wierszy i liczności [283, 562]. "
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
import random
import numpy as np
import pandas as pd
import json
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import re
import time

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# Drop rows where target is NaN
data = data.dropna(subset=['Utility'])

# Drop features with no predictive signal
drop_cols = ['Map_Ref', 'Rep']
data = data.drop(columns=drop_cols, errors='ignore')

# Define X and y
y = data['Utility']
X = data.drop(columns=['Utility'])

# Helper function to parse latitude strings to numeric
def parse_lat(val):
    if pd.isna(val):
        return np.nan
    val = str(val)
    val = val.replace(' ', '')
    
    # Check if it's already a number
    try:
        return float(val)
    except ValueError:
        pass
    
    # Try to match pattern like 123.45S or 123.45E
    match = re.match(r'^([\d.]+)([NSEW])$', val)
    if match:
        num_part = float(match.group(1))
        dir_part = match.group(2)
        if dir_part in ['S', 'W']:
            return -num_part
        else:
            return num_part
    
    # If all else fails, try extracting first number
    match = re.search(r'([\d.]+)', val)
    if match:
        return float(match.group(1))
    
    return np.nan

# Apply parsing to Latitude if it exists
if 'Latitude' in X.columns:
    X['Latitude'] = X['Latitude'].apply(parse_lat)
    X['Latitude'] = pd.to_numeric(X['Latitude'], errors='coerce')

# Identify columns based on current X
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()

# Ensure 'Latitude' is in numerical cols if it was parsed
if 'Latitude' in X.columns and 'Latitude' not in numerical_cols:
    numerical_cols.append('Latitude')

# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# === FEATURE_ENGINEERING_START ===
# Define column groups for the preprocessor
# Based on requirements: Encode 'Abbrev', 'Locality', 'Sp' using TargetEncoder.
# Other categoricals (Latitude, Map_Ref, etc.) should be handled appropriately.
# Note: Latitude parsing is done in DATA_LOADING. We treat it as numeric here.

# Identify columns dynamically based on data types after loading
# We need to separate columns for TargetEncoding vs OneHot vs Numeric

# Target Encoding columns (Low cardinality, categorical)
target_enc_cols = ['Abbrev', 'Locality', 'Sp']

# Columns to drop (already dropped in DATA_LOADING, but ensure they are not processed)
drop_check_cols = ['Map_Ref', 'Rep']

# Get remaining categorical columns that are NOT in target_enc_cols
# We will use OneHotEncoder for these to avoid leakage issues with TargetEncoder on high cardinality or unseen categories in CV if not handled carefully.
# However, the requirement specifies TargetEncoder for specific cols. Let's stick to that.
# Any other categorical columns (if any remain, e.g., if 'Latitude' wasn't parsed to numeric perfectly) should be OneHot encoded.

# Re-identify columns after DATA_LOADING modifications
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()

# Remove target_enc_cols from categorical_cols for the OneHot transformer
other_cat_cols = [col for col in categorical_cols if col not in target_enc_cols]

# Ensure numerical_cols includes parsed Latitude if it's numeric
if 'Latitude' in X.columns and 'Latitude' not in numerical_cols:
    numerical_cols.append('Latitude')
    other_cat_cols = [col for col in other_cat_cols if col != 'Latitude']

# Transforms
# 1. Numerical: Impute + Scale
num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler())
])

# 2. Target Encoding: Impute (optional, TE handles missing) + TargetEncoder
# TargetEncoder in category_encoders handles missing values by using the mean of the target for that column or global mean.
# We wrap it in a simple pipeline to ensure consistency with ColumnTransformer.
# Note: TargetEncoder requires y for fitting. ColumnTransformer passes y to transformers if they are in the pipeline.
target_enc_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')), # TE can handle NaN, but imputing ensures robustness
    ('encoder', TargetEncoder(cols=target_enc_cols, handle_unknown='value', unknown_value=0))
])

# 3. Other Categoricals: OneHot
if other_cat_cols:
    other_cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
else:
    other_cat_transformer = None

# Build ColumnTransformer
transformers = []

# Add Numerical
if numerical_cols:
    transformers.append(('num', num_transformer, numerical_cols))

# Add Target Encoding
if target_enc_cols:
    # Ensure we only pass columns that exist
    valid_target_cols = [col for col in target_enc_cols if col in X.columns]
    if valid_target_cols:
        transformers.append(('target_enc', target_enc_transformer, valid_target_cols))

# Add Other Categoricals
if other_cat_cols and other_cat_transformer:
    valid_other_cols = [col for col in other_cat_cols if col in X.columns]
    if valid_other_cols:
        transformers.append(('other_cat', other_cat_transformer, valid_other_cols))

preprocessor = ColumnTransformer(
    transformers=transformers,
    remainder='drop'
)

# === FEATURE_ENGINEERING_END ===
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is included in the preprocessor pipeline above (RobustScaler)
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
# Use a simpler model with fixed hyperparameters to avoid timeout from RandomizedSearchCV
from sklearn.ensemble import GradientBoostingClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Use fixed hyperparameters instead of RandomizedSearchCV to prevent timeout
base = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', GradientBoostingClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        random_state=42
    ))
])

model = base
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
if len(y) != 588 or _guard_counts != [82, 83, 103, 144, 176]:
    raise RuntimeError(
        "ZMIANA ZADANIA: po wczytaniu danych jest " + str(len(y)) + " wierszy i liczności klas "
        + str(_guard_counts) + ", a dane wejściowe mają 588 wierszy i liczności [82, 83, 103, 144, 176]. "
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
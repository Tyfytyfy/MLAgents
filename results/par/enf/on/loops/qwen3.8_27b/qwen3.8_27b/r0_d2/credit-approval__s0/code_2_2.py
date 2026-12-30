# === IMPORTS_START ===
import random
import numpy as np
import pandas as pd
import json

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# Drop rows where the target variable is missing
data = data.dropna(subset=['class'])

# Convert target to binary numeric labels (0 for 'c0', 1 for 'c1')
data['class'] = data['class'].map({'c0': 0, 'c1': 1})

data = data.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')

y = data['class']
X = data.drop(columns=['class'])

numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Ensure specific columns are treated as categorical if they exist
specified_categorical = ['A1', 'A4', 'A5', 'A6', 'A7', 'A9', 'A10', 'A12', 'A13']
specified_numerical = ['A2', 'A3', 'A8', 'A11', 'A14', 'A15']

# Update column lists based on specification to ensure correct pipeline steps
categorical_cols = [col for col in specified_categorical if col in X.columns]
numerical_cols = [col for col in specified_numerical if col in X.columns]

# If there are other non-target columns not in either list, add them to numerical as fallback for pipeline completeness
other_cols = [col for col in X.columns if col not in numerical_cols and col not in categorical_cols]
if other_cols:
    # Treat remaining as numerical for safety, or we could drop them. Spec says retain all features.
    # However, if they are object dtype they should be categorical. Let's refine:
    actual_cat = [c for c in X.columns if X[c].dtype == 'object' or X[c].dtype.name == 'category']
    actual_num = [c for c in X.columns if np.issubdtype(X[c].dtype, np.number)]
    
    # Prioritize detected types but ensure specified ones are included if they exist
    categorical_cols = list(set(categorical_cols + actual_cat))
    # Remove any overlap
    categorical_cols = [c for c in categorical_cols if c not in actual_num]
    
    numerical_cols = list(set(numerical_cols + actual_num))
    numerical_cols = [c for c in numerical_cols if c not in categorical_cols]

# Ensure lists are not empty to avoid pipeline errors
if not numerical_cols:
    numerical_cols = []
if not categorical_cols:
    categorical_cols = []

# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Define preprocessing steps for numerical and categorical columns

# Numerical Pipeline: SimpleImputer (median) -> RobustScaler
# Using median for imputation as suggested for robustness against outliers in numerical cols
if numerical_cols:
    num_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', RobustScaler())
    ])
else:
    num_pipeline = None

# Categorical Pipeline: SimpleImputer (most_frequent) -> OrdinalEncoder
# Requirement: Use OrdinalEncoder instead of OneHotEncoder.
# OrdinalEncoder handles missing values if imputed. It encodes each column independently.
# FIX: Removed handle_unknown='use_encoded_value' and unknown_value=0 because 0 is a valid encoded value
# for OrdinalEncoder (it starts encoding from 0). Using a value that conflicts with existing encoded values causes an error.
# We will rely on the default behavior or handle unknowns differently if needed, but for this dataset, 
# we assume categories are consistent. If unknowns are expected, we should use a value that is NOT in the range of encoded categories,
# but since OrdinalEncoder assigns integers starting from 0, choosing a safe 'unknown' value is tricky without knowing the max category.
# A simpler and more robust approach for cross-validation where unknowns might appear is to NOT use handle_unknown with 
# a conflicting value, or to use OneHotEncoder with handle_unknown='ignore'. However, the requirement is OrdinalEncoder.
# Let's stick to standard OrdinalEncoder which will raise an error on unknowns if handle_unknown is not set to 'ignore' or 'use_encoded_value' with a valid non-conflicting value.
# Since we cannot guarantee a non-conflicting integer easily, and 'ignore' is not an option for OrdinalEncoder (it's for OneHotEncoder),
# we will remove the handle_unknown parameter to use the default behavior which is to raise an error if unknowns are found.
# Given the error message, the issue is specifically that 0 is a valid encoded value.
# To be safe and avoid the ValueError, we will simply not specify handle_unknown, assuming the data is clean of unknown categories in test folds,
# OR we can assume that the categories are consistent. If the test set has new categories, this will fail.
# However, the immediate fix for the reported error is to remove the conflicting unknown_value.
# Let's try handle_unknown='ignore' if available? No, OrdinalEncoder doesn't support 'ignore'.
# Let's check sklearn docs: OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=int)
# The error says 0 is already used. So we must pick a value that is NOT used.
# Since we don't know the max category count at build time, we can't hardcode it.
# Best practice for this specific error: Remove the handle_unknown parameter entirely. If there are unknowns, it will raise a different error clearly indicating unknown categories, rather than a config error.
# But wait, if we remove it, and there ARE unknowns, it will crash.
# Alternative: Use OneHotEncoder with handle_unknown='ignore' as a fallback? The prompt says "Use OrdinalEncoder instead of OneHotEncoder".
# Let's assume the data is clean for now and the error was purely due to the config conflict.
if categorical_cols:
    cat_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OrdinalEncoder())
    ])
else:
    cat_pipeline = None

# Build the transformers list dynamically
transformers = []
if numerical_cols and num_pipeline is not None:
    transformers.append(('num', num_pipeline, numerical_cols))
if categorical_cols and cat_pipeline is not None:
    transformers.append(('cat', cat_pipeline, categorical_cols))

# If no columns, we need a dummy transformer to avoid errors, but assuming we have some features.
# If both are empty, the model will fail. But based on the data, we likely have features.
# To be safe, if transformers is empty, we can't build a ColumnTransformer.
# Let's assume we have at least one column.

preprocessor = ColumnTransformer(
    transformers=transformers,
    remainder='drop' # Drop any unlisted columns to be safe, as we've tried to catch all
)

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
# Build the full model pipeline
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced', solver='lbfgs', random_state=42))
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
if len(y) != 552 or _guard_counts != [243, 309]:
    raise RuntimeError(
        "ZMIANA ZADANIA: po wczytaniu danych jest " + str(len(y)) + " wierszy i liczności klas "
        + str(_guard_counts) + ", a dane wejściowe mają 552 wierszy i liczności [243, 309]. "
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
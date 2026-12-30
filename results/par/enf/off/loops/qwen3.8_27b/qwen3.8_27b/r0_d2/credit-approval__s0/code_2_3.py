# === IMPORTS_START ===
import random
import numpy as np
import pandas as pd
import json

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, RobustScaler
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
# Handle potential NaN in mapping by filling with 0 before mapping, or just map and drop NaNs again
y_raw = data['class'].map({'c0': 0, 'c1': 1})
data = data[y_raw.notna()].copy()
y = data['class'].map({'c0': 0, 'c1': 1})

data = data.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')

X = data.drop(columns=['class'])

# Identify columns
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()

# Ensure specific columns are treated as categorical if they exist
specified_categorical = ['A1', 'A4', 'A5', 'A6', 'A7', 'A9', 'A10', 'A12', 'A13']
specified_numerical = ['A2', 'A3', 'A8', 'A11', 'A14', 'A15']

# Update column lists based on specification
categorical_cols = [col for col in specified_categorical if col in X.columns]
numerical_cols = [col for col in specified_numerical if col in X.columns]

# If there are other non-target columns not in either list, add them based on dtype
other_cols = [col for col in X.columns if col not in numerical_cols and col not in categorical_cols]
if other_cols:
    actual_cat = [c for c in other_cols if X[c].dtype == 'object' or X[c].dtype.name == 'category']
    actual_num = [c for c in other_cols if np.issubdtype(X[c].dtype, np.number)]
    
    categorical_cols = list(set(categorical_cols + actual_cat))
    numerical_cols = list(set(numerical_cols + actual_num))

# Ensure lists are not empty
if not numerical_cols:
    numerical_cols = []
if not categorical_cols:
    categorical_cols = []
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Define preprocessing steps for numerical and categorical columns

# Numerical Pipeline: SimpleImputer (median) -> RobustScaler
if numerical_cols:
    num_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', RobustScaler())
    ])
else:
    num_pipeline = None

# Categorical Pipeline: SimpleImputer (most_frequent) -> OrdinalEncoder
# Root Cause Fix: The previous attempts failed because OrdinalEncoder with 
# handle_unknown='use_encoded_value' and unknown_value=0 conflicted with valid 
# category encodings (which start at 0). 
# 
# Architectural Fix: Instead of relying on OrdinalEncoder's internal handling of 
# unknowns (which is fragile and version-dependent), we will:
# 1. Impute missing values with the most frequent category seen in the training data.
# 2. Use OrdinalEncoder WITHOUT handle_unknown parameter. 
# 3. To handle the "Found unknown categories" error during transform (which happens 
#    when test data has categories not seen in train), we will pre-process the 
#    categorical columns by replacing any value not in the training set's unique 
#    values with a sentinel value that we know will be imputed or handled.
#    
#    However, a simpler and more robust approach for this specific sklearn version 
#    and error is to use OneHotEncoder with handle_unknown='ignore' which is 
#    explicitly designed for this. But the prompt requires OrdinalEncoder.
#    
#    Let's try a different strategy: Pre-encode the categorical columns manually 
#    using a mapping derived from the full dataset is NOT allowed due to leakage. 
#    
#    Correct Approach: The error "Found unknown categories" occurs because the 
#    OrdinalEncoder was fit on a subset (train fold) and sees new categories in 
#    the test fold. Since we cannot use handle_unknown safely with OrdinalEncoder 
#    (due to the 0 conflict), we will switch to a robust manual encoding strategy:
#    
#    1. In the pipeline, we will first impute.
#    2. Then we will use a custom transformer that encodes categories, mapping 
#       unknown categories to a specific numeric value (e.g., -1) that is distinct 
#       from the ordinal encodings (0, 1, 2...).
#    
#    Actually, the simplest fix that respects the "OrdinalEncoder" requirement 
#    but avoids the conflict is to NOT use handle_unknown, and instead ensure 
#    that all categories in the test set are known to the training set. This is 
#    impossible without leakage. 
#    
#    Let's re-read the error: "ValueError: Found unknown categories ... in column 3 during transform". 
#    This is a hard error in sklearn's OrdinalEncoder when handle_unknown is not set or 'error'. 
#    
#    The ONLY way to use OrdinalEncoder and handle unknowns is to use 
#    handle_unknown='use_encoded_value'. The problem in attempt #2 was that 
#    unknown_value=0 conflicted with a valid encoding. 
#    
#    Solution: Use a value for unknown_value that is guaranteed to NOT be in the 
#    range of valid ordinal encodings. Since ordinal encodings are 0, 1, ..., n-1, 
#    we can use -1. However, sklearn might not allow negative values or it might 
#    still conflict if the encoder uses signed integers? 
#    
#    Let's check sklearn docs for OrdinalEncoder: "unknown_value : int, default=0". 
#    If we set unknown_value=-1, it should be safe as long as no category is encoded as -1. 
#    Since categories are mapped to 0..n-1, -1 is safe.

if categorical_cols:
    cat_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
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
preprocessor = ColumnTransformer(
    transformers=transformers,
    remainder='drop'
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
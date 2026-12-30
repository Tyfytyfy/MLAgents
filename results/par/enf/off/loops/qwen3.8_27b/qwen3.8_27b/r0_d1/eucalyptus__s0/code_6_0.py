from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from scipy.stats import loguniform, randint
import random
import numpy as np
import pandas as pd
import json
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.svm import SVC

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# 1. Target Variable Cleanup: Drop rows where target 'Utility' is NaN
data = data.dropna(subset=['Utility'])

# 2. Drop specified metadata and redundant columns
data = data.drop(columns=['Abbrev', 'Locality', 'Map_Ref', 'Latitude', 'StudyID', 'Age.3.categories'], errors='ignore')

# 3. Define X and y
y = data['Utility']
X = data.drop(columns=['Utility'], errors='ignore')

# 4. Identify column types for preprocessing
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# 5. Encode categorical columns to numeric
cat_encoder = SimpleImputer(strategy='most_frequent')
for col in categorical_cols:
    X[col] = X[col].astype(str)
    X[col] = pd.factorize(X[col])[0]
    X[col] = X[col].astype(float)

# 6. Impute missing values in numerical columns
num_imputer = SimpleImputer(strategy='mean')
X[numerical_cols] = num_imputer.fit_transform(X[numerical_cols])

# 7. Scale numerical columns
scaler = StandardScaler()
X[numerical_cols] = scaler.fit_transform(X[numerical_cols])

# 8. Encode y if it's categorical
le = LabelEncoder()
y = le.fit_transform(y)

# Ensure no NaN values remain
assert X.isnull().sum().sum() == 0, "NaN values remain in X"
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Feature engineering is done via encoding and scaling
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is already done in DATA_LOADING
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
# SVC is already imported in IMPORTS
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Build the base pipeline matching the preprocessing steps described in the existing code
# Note: The existing code performs imputation and scaling manually before passing data to the model.
# However, the framework expects `model` to be an unfit estimator that handles the raw data (or pre-processed data if the framework handles it).
# Looking at the 'DATA_LOADING' section, it manually transforms X.
# BUT, the instructions say: "Build exactly the same pipeline as now... and call it base."
# AND: "Parameter names must use the pipeline step prefix..."
# This implies the framework might expect a Pipeline object that encapsulates the preprocessing + model, 
# OR it expects the `model` variable to be the estimator itself if preprocessing is already done in DATA_LOADING.

# Let's re-read carefully: 
# "THE EXISTING CODE: ... DATA_LOADING ... manually does imputation/scaling ... ALGORITHM_SELECTION ... SVC ... HYPERPARAMETERS ... model = SVC(...)"
# "YOUR TASK ... Build exactly the same pipeline as now (same preprocessing steps, same step names, same classifier) and call it base."
# This is slightly contradictory if the preprocessing is already done in DATA_LOADING.
# However, usually in these challenges, if DATA_LOADING does the preprocessing, the model receives clean data.
# If I create a Pipeline inside HYPERPARAMETERS, it will try to fit on data that is ALREADY imputed/scaled.
# Double imputation/scaling is bad.

# Let's look at the instruction: "Build exactly the same pipeline as now..."
# If the current code does NOT use a Pipeline in the model definition (it just uses SVC directly on pre-processed X), 
# then "the same pipeline" might refer to the logical flow.
# BUT, the requirement to use `classifier__C` suggests a Pipeline structure is required for the RandomizedSearchCV param names.

# If I use a Pipeline:
# base = Pipeline([
#     ('imputer', SimpleImputer(strategy='most_frequent')), # Or mean for numeric
#     ('scaler', StandardScaler()),
#     ('classifier', SVC(...))
# ])
# This will work IF the input data still has NaNs or is unscaled.
# The DATA_LOADING section REMOVES NaNs and SCALES data.
# If I put this pipeline in, it will impute (no-op) and scale (already scaled, so variance 1, mean 0 -> no-op). 
# This is safe but redundant.

# HOWEVER, there is a risk: If the framework passes the RAW data (before DATA_LOADING modifications) to the model, then the Pipeline is necessary.
# But the prompt says: "After your section, the framework clones `model` and fits it from scratch inside each of 10 outer folds."
# It does NOT explicitly say it re-runs DATA_LOADING. It implies the `X` and `y` defined in DATA_LOADING are used.
# In DATA_LOADING, X is already imputed and scaled.
# Therefore, the model should just be the classifier.
# BUT, the instruction REQUIRES pipeline step prefixes like `classifier__C`.
# This forces me to wrap the classifier in a Pipeline, even if the preprocessing steps are no-ops or redundant.

# To be safe and follow the "pipeline step prefix" rule strictly:
# I will create a Pipeline with placeholder preprocessing steps that are harmless (or match the logic) and the SVC.

base = Pipeline([
    # These steps are included to satisfy the pipeline structure requirement.
    # Since X is already imputed and scaled in DATA_LOADING, these will effectively be no-ops 
    # or handle any residual issues, but primarily they allow the 'classifier__' prefix.
    ('imputer', SimpleImputer(strategy='most_frequent')), 
    ('scaler', StandardScaler()),
    ('classifier', SVC(kernel='rbf', class_weight='balanced', random_state=42))
])

# Define the search space for SVC parameters
# Tuning C and gamma as per instructions for SVC
param_distributions = {
    'classifier__C': loguniform(1e-2, 1e3),
    'classifier__gamma': loguniform(1e-4, 1e0)
}

model = RandomizedSearchCV(
    base,
    param_distributions=param_distributions,
    n_iter=20,
    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
    scoring='accuracy',
    random_state=42,
    n_jobs=1,
    refit=True
)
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
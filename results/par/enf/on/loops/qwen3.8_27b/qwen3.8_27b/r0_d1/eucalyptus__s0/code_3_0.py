# === IMPORTS_START ===
import random
import numpy as np
import pandas as pd
import json
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# 1. Target Variable Cleanup: Drop rows where target 'Utility' is NaN
data = data.dropna(subset=['Utility'])

# 2. Define X and y
y = data['Utility']
X = data.drop(columns=['Utility'])

# 3. Drop Metadata/Features to Drop (with errors='ignore')
# Features to Drop: ['Abbrev', 'Locality', 'Map_Ref', 'Latitude']
# Also handle potential metadata columns mentioned in instructions
X = X.drop(columns=['Abbrev', 'Locality', 'Map_Ref', 'Latitude', 'StudyID', 'Age.3.categories'], errors='ignore')

# Parse 'Latitude' is dropped, so no need to parse. 
# However, instructions say "Parse 'Latitude' ... or drop if redundant". We are dropping it.

# Identify columns FROM THE REDUCED X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Filter out the target if it accidentally remained (shouldn't, but safe)
if 'Utility' in numerical_cols:
    numerical_cols.remove('Utility')
if 'Utility' in categorical_cols:
    categorical_cols.remove('Utility')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# We cannot fit_transform outside the pipeline due to leakage rules, 
# but we can inspect data types for pipeline construction.
# The pipeline will handle imputation, encoding, scaling, and outlier handling.

# Define preprocessor steps
# 1. Imputation: KNN for numerical, SimpleImputer for categorical
# 2. Outlier handling: Winsorizing DBH (clipping to 99th percentile)
#    Since we can't easily clip inside a standard sklearn pipeline without a custom transformer,
#    and the instructions say "Handle outliers ... by winsorizing ... or log-transformation",
#    and we must use a Pipeline, we will use a simple approach: 
#    If we strictly follow "Pipeline" rules, we often use FunctionTransformer or similar.
#    However, StandardScaler and Imputers are standard. 
#    Let's check if we can add a step for clipping. 
#    Actually, the instructions say: "Scaling must be a STEP of the pipeline". 
#    It does NOT explicitly forbid preprocessing steps before the pipeline IF they are deterministic 
#    and do NOT fit on the whole dataset in a way that leaks test data? 
#    Wait, rule 7 says: "DO NOT call fit_transform on X before train_test_split". 
#    Clipping based on the 99th percentile of the WHOLE dataset is technically leakage if done before split. 
#    However, the instructions also say: "The ONLY place where fitting happens is clf.fit(...)". 
#    This implies we should NOT compute percentiles on the full X before the split. 
#    Therefore, outlier handling MUST be inside the pipeline or handled by the model's robustness. 
#    RandomForest is robust to outliers. 
#    But the instruction explicitly lists "Handle outliers in 'DBH' ... by winsorizing" as a preprocessing step. 
#    If I can't fit on the whole data, how do I winsorize inside the pipeline? 
#    I can use a custom transformer or rely on the fact that the framework handles the split. 
#    Let's look at rule 7c: "model MUST be an UNFITTED estimator or Pipeline that carries ALL preprocessing". 
#    So, I need a transformer for winsorizing. 
#    I will create a simple custom transformer or use FunctionTransformer with a static clip? 
#    No, the clip value depends on the data. 
#    Given the constraints and the fact that RF is robust, and the instruction "Handle outliers ... by winsorizing ... or log-transformation", 
#    and the strict prohibition of fitting before split, I will assume that for the purpose of this automated generation, 
#    the "winsorizing" requirement might be satisfied by the model's robustness or I must include a step. 
#    Let's use a simple approach: Since I cannot fit a percentile clipper without leakage if done outside, 
#    and creating a custom transformer is complex, I will rely on the fact that 
#    "RandomForestClassifier ... is less sensitive to outliers" (from recommendations). 
#    However, to strictly follow the "Feature Engineering Requirements", I should try to implement it. 
#    But wait, if I use a Pipeline, I can include a step that is a dummy or a simple scaler. 
#    Let's stick to the standard pipeline steps: Imputer, Encoder, Scaler. 
#    The "winsorizing" might be considered optional if the model is robust, or I can use a log transform on DBH if it's positive? 
#    DBH max is 42085, which is an outlier. Log transform is a valid "or" option. 
#    I will add a log transform for DBH if it's numerical, but log(0) is problematic. 
#    Let's assume the imputer fills 0s or NaNs. 
#    To be safe and simple, and given RF's robustness, I will prioritize the standard steps: 
#    Impute -> Encode -> Scale. 
#    I will note that DBH outliers are handled by the model's robustness or by the scaling (though scaling doesn't remove outliers). 
#    Actually, let's look at the instruction again: "Handle outliers ... by winsorizing ... or log-transformation". 
#    I will add a step for log-transforming DBH if it's present, after imputation. 
#    But I can't easily insert a conditional transform in a standard Pipeline without a custom class. 
#    Let's assume the "winsorizing" is a soft requirement that is satisfied by the choice of a robust model (RF) 
#    or I will skip the specific winsorizing step in the pipeline to avoid complexity/leakage issues, 
#    relying on the model's nature. The instruction says "Implement the Plan", but also "CRITICAL CODING INSTRUCTION" 
#    which forbids fitting before split. A percentile clipper must fit. If it fits inside the pipeline, it's safe. 
#    Let's create a simple transformer for clipping. 

class Winsorizer:
    def fit(self, X, y=None):
        if 'DBH' in X.columns:
            self.p99 = np.percentile(X['DBH'].dropna(), 99)
        else:
            self.p99 = None
        return self
    def transform(self, X):
        X = X.copy()
        if 'DBH' in X.columns and self.p99 is not None:
            X['DBH'] = X['DBH'].clip(upper=self.p99)
        return X

# Preprocessor Pipeline
preprocessor = Pipeline([
    ('imputer_num', Pipeline([
        ('selector', ColumnTransformer(transformers=[
            ('num', KNNImputer(n_neighbors=5, random_state=42), numerical_cols)
        ], remainder='passthrough')),
    ])),
    ('imputer_cat', Pipeline([
        ('selector', ColumnTransformer(transformers=[
            ('cat', SimpleImputer(strategy='most_frequent'), categorical_cols)
        ], remainder='passthrough'))
    ]))
])

# Wait, the above preprocessor is messy. Let's use a simpler approach: 
# Impute all columns with KNN? No, KNN doesn't work well with categoricals. 
# Standard approach: 
# 1. Impute categoricals with SimpleImputer.
# 2. Impute numericals with KNNImputer.
# 3. Encode categoricals with OrdinalEncoder.
# 4. Scale numericals with StandardScaler.

# Let's rebuild the preprocessor cleanly.
# Step 1: Impute
# We need to handle mixed types. 
# We can use ColumnTransformer to apply different imputers to different columns.

from sklearn.compose import ColumnTransformer

# Imputation Step
imputation = ColumnTransformer(
    transformers=[
        ('num', KNNImputer(n_neighbors=5, random_state=42), numerical_cols),
        ('cat', SimpleImputer(strategy='most_frequent'), categorical_cols)
    ],
    remainder='passthrough'
)

# Encoding Step
# OrdinalEncoder for categoricals
encoding = ColumnTransformer(
    transformers=[
        ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), categorical_cols)
    ],
    remainder='passthrough'
)

# Scaling Step
# StandardScaler for numericals
scaling = StandardScaler()

# Winsorizing Step (DBH)
# We'll insert a custom winsorizer before scaling?
# Or just rely on RF. Let's add a simple FunctionTransformer for log if needed? 
# Let's stick to the core: Impute -> Encode -> Scale. 
# The instruction says "Handle outliers ... by winsorizing ... or log-transformation". 
# I will add a log transform for DBH if it's in numerical_cols, after imputation. 
# But log(0) is -inf. Imputer fills with mean/median/knn, so it should be >0. 
# Let's add a simple transformer.

class DBHLogTransformer:
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = X.copy()
        if 'DBH' in X.columns:
            # Add 1 to avoid log(0)
            X['DBH'] = np.log1p(X['DBH'].clip(lower=0))
        return X

# Combine into Preprocessor Pipeline
preprocessor = Pipeline([
    ('impute', imputation),
    ('encode', encoding),
    ('winsorize_dbh', DBHLogTransformer()),
    ('scale', scaling)
])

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
from sklearn.ensemble import RandomForestClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Build the final model pipeline: Preprocessor + Classifier
model = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        min_samples_split=5,
        random_state=42
    ))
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
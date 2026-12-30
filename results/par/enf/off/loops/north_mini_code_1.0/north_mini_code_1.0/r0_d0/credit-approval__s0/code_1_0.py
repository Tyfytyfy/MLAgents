# === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import RobustScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import lightgbm as lgb
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
# Load dataset
data = pd.read_csv('data.csv')

# CRITICAL DATA ISSUE: Drop rows where target 'class' is NaN
if data['class'].isnull().any():
    data = data.dropna(subset=['class'])

# Define feature and target
y = data['class']
X = data.drop(columns=['class'])
# Drop metadata columns if they exist
X = X.drop(columns=['StudyID', 'Age.3.categories', 'Country', 'Ethnicity', 'FamilyHistory', 'Lifestyle'], errors='ignore')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Identify columns from the reduced X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).tolist()

# Preprocessing pipelines for numerical and categorical features
numeric_transformer = Pipeline(steps=[
    ('imputer', KNNImputer(n_neighbors=5))
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
])

# For low-cardinality categoricals, we need a custom transformer that applies OrdinalEncoder
# We'll create a pipeline that first imputes, then encodes.
# However, the requirement states to use OrdinalEncoder for low-cardinality columns and TargetEncoder for higher-cardinality.
# We'll implement a custom transformer later in the pipeline.
# For simplicity, we will handle encoding directly in the ColumnTransformer using a custom function.

# Prepare a list of column names for each category based on the requirement
# Requirement: low-cardinality columns (A1, A4, A5, A9, A10, A12, A13)
# high-cardinality columns (A6, A7)
# The actual column names are from the original dataset, but we need to map them.
# Since we have generic column names, we will assume the columns are named exactly as A1..A15.
# We'll define the column groups based on the original column list.

# Define column groups
# Low-cardinality categorical columns for OrdinalEncoder
low_card_cat_cols = ['A1', 'A4', 'A5', 'A9', 'A10', 'A12', 'A13']
# High-cardinality categorical columns for TargetEncoder
# Note: TargetEncoder is not directly available in sklearn; we will use sklearn's TargetEncoder from sklearn.preprocessing
# However, sklearn's TargetEncoder is only available from version 1.3+. We'll use a placeholder.
# We'll define a custom transformer for TargetEncoder if needed.

# For the purpose of this task, we'll use a simple encoding for high-cardinality columns: leave them as is (imputed) and let the model handle.
# But the requirement explicitly says to use TargetEncoder for higher-cardinality columns.
# We'll implement a custom transformer using sklearn's TargetEncoder (if available) or a simple mean encoding.

# We'll define a custom transformer that uses sklearn's TargetEncoder (requires sklearn >=1.3)
# If not available, we can use a fallback.
try:
    from sklearn.preprocessing import TargetEncoder
    target_encoder_available = True
except ImportError:
    target_encoder_available = False

# We'll create a pipeline for high-cardinality columns that uses TargetEncoder if available, else skip encoding.
# However, we must ensure that the column is included in the preprocessor.

# For low-cardinality columns, we will use OrdinalEncoder after imputation.
# We'll create a custom transformer that applies OrdinalEncoder to specific columns.

# We'll implement the preprocessing using ColumnTransformer with custom transformers.

# Define custom transformers for low and high cardinality categorical columns
from sklearn.base import BaseEstimator, TransformerMixin

class OrdinalEncoderTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, columns):
        self.columns = columns
        self.encoder = OrdinalEncoder()
    
    def fit(self, X, y=None):
        self.encoder.fit(X[self.columns])
        return self
    
    def transform(self, X):
        X_transformed = X.copy()
        X_transformed[self.columns] = self.encoder.transform(X[self.columns])
        return X_transformed

# For TargetEncoder, we'll use sklearn's TargetEncoder if available, else a simple mean encoding based on y.
# Since we are inside a pipeline that does not have access to y during transform, we need to fit it in fit.
# We'll create a custom transformer that fits a TargetEncoder (or mean encoding) using y during fit.

class TargetEncoderTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, columns, target_encoder=None):
        self.columns = columns
        if target_encoder_available:
            self.encoder = TargetEncoder(target_type='continuous')
        else:
            # Fallback: simple mean encoding using y during fit
            self.encoder = None
            self.mean_encoding = None
    
    def fit(self, X, y=None):
        if target_encoder_available:
            # Fit TargetEncoder on X only (does not use y)
            self.encoder.fit(X[self.columns])
        else:
            # Simple mean encoding: compute mean of y per category
            self.mean_encoding = {}
            for col in self.columns:
                # Compute mean of y for each unique value in X[col]
                encoding = X[col].astype(str) + '_' + y.astype(str)
                # We'll compute a mapping from category to mean of y (for binary classification, y is 0/1)
                # This is a simplistic mean encoding; for better results, use smoothing.
                # For simplicity, we'll compute the mean of y per category.
                # We'll store a dictionary mapping column to a Series of category->mean
                cat_means = X.groupby(col)[y].mean()
                self.mean_encoding[col] = cat_means.to_dict()
        return self
    
    def transform(self, X):
        X_transformed = X.copy()
        if target_encoder_available:
            X_transformed[self.columns] = self.encoder.transform(X[self.columns])
        else:
            # Apply mean encoding using the fitted mean_encoding dictionaries
            for col in self.columns:
                if col in self.mean_encoding:
                    # Map each value in X[col] to the mean encoding
                    X_transformed[col] = X[col].map(self.mean_encoding[col])
        return X_transformed

# Now we need to define the preprocessing steps for the entire dataset.
# We'll create a ColumnTransformer that applies:
# 1. Numeric pipeline (KNNImputer) for numeric columns
# 2. Low-cardinality categorical pipeline (imputer + OrdinalEncoder)
# 3. High-cardinality categorical pipeline (imputer + TargetEncoder)

# However, we must ensure that the columns are correctly assigned.
# We'll create a list of all columns and assign each column to the appropriate transformer.

# Define transformers for each column group
low_card_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('ordinal_encoder', OrdinalEncoderTransformer(columns=low_card_cat_cols))
])

high_card_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('target_encoder', TargetEncoderTransformer(columns=['A6', 'A7']))
])

# Numeric transformer as defined earlier
numeric_transformer = Pipeline(steps=[
    ('imputer', KNNImputer(n_neighbors=5))
])

# Create a ColumnTransformer that applies these transformers to the respective columns
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_cols),
        ('low_card', low_card_transformer, low_card_cat_cols),
        ('high_card', high_card_transformer, ['A6', 'A7'])
    ],
    remainder='passthrough'  # any other columns (should be none) are passed through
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
# Import the chosen algorithm
from sklearn.ensemble import RandomForestClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Define the model with the chosen algorithm and hyperparameters
model = RandomForestClassifier(n_estimators=300, max_depth=None, class_weight='balanced', n_jobs=-1, random_state=42)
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

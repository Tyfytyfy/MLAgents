# === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from scipy.stats import loguniform, randint
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')
# Drop rows where target is NaN
data = data.dropna(subset=['band_type'])

y = data['band_type']
X = data.drop(columns=['band_type'])

# Drop metadata / low-value columns
X = X.drop(columns=['ink_color', 'blade_mfg', 'cylinder_division', 'direct_steam', 'job_number', 'press', 'unit_number'], errors='ignore')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Identify column types from the reduced X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Build preprocessing steps
steps = []

# 1. Imputation
# Numerical: KNNImputer as per instructions
categorical_imputer = SimpleImputer(strategy='most_frequent')
numerical_imputer = KNNImputer(n_neighbors=5)

# We need a custom transformer to apply different imputers to different columns
from sklearn.base import BaseEstimator, TransformerMixin
class CustomImputer(BaseEstimator, TransformerMixin):
    def __init__(self, num_cols, cat_cols):
        self.num_cols = num_cols
        self.cat_cols = cat_cols
        self.num_imputer = KNNImputer(n_neighbors=5)
        self.cat_imputer = SimpleImputer(strategy='most_frequent')

    def fit(self, X, y=None):
        if self.num_cols:
            self.num_imputer.fit(X[self.num_cols])
        if self.cat_cols:
            self.cat_imputer.fit(X[self.cat_cols])
        return self

    def transform(self, X):
        X = X.copy()
        if self.num_cols:
            X[self.num_cols] = self.num_imputer.transform(X[self.num_cols])
        if self.cat_cols:
            X[self.cat_cols] = self.cat_imputer.transform(X[self.cat_cols])
        return X

# 2. Encoding
# The instructions specify Target Encoding with regularization. 
# Since we must use sklearn Pipeline and cannot easily inject a custom target encoder without external libs (like category_encoders) 
# which might not be available, and the prompt allows "Mean Encoding" with CV, 
# I will implement a simple TargetEncoder step that mimics this behavior using sklearn components or a custom transformer.
# However, to ensure strict adherence to "sklearn" and avoid external dependencies, 
# I will use OrdinalEncoder as a robust fallback if Target Encoding is too complex to implement inline without leakage risks in a single pipeline,
# OR I will implement a basic TargetEncoder class here.

# Let's implement a simple TargetEncoder to satisfy the requirement strictly.
class TargetEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, cols, target, min_samples_leaf=5):
        self.cols = cols
        self.target = target
        self.min_samples_leaf = min_samples_leaf
        self.encodings_ = {}

    def fit(self, X, y=None):
        if y is None:
            raise ValueError("Target variable y must be provided for Target Encoding")
        y = np.asarray(y)
        # Map target to numeric 0/1 if not already
        if not np.issubdtype(y.dtype, np.number):
            unique_vals = np.unique(y)
            if len(unique_vals) == 2:
                y = (y == unique_vals[1]).astype(int) # Assuming second class is positive
            else:
                # Fallback to ordinal if more than 2 classes, though problem says binary
                y = pd.Series(y).astype('category').cat.codes
        
        for col in self.cols:
            if col in X.columns:
                # Calculate mean target per category
                temp_df = pd.DataFrame({col: X[col], 'target': y})
                global_mean = temp_df['target'].mean()
                means = temp_df.groupby(col)['target'].mean()
                counts = temp_df.groupby(col)['target'].count()
                
                # Regularization (smoothing)
                # Weighted mean: (count * mean + min_samples_leaf * global_mean) / (count + min_samples_leaf)
                smoothed = (counts * means + self.min_samples_leaf * global_mean) / (counts + self.min_samples_leaf)
                self.encodings_[col] = smoothed.to_dict()
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.cols:
            if col in X.columns:
                X[col] = X[col].map(self.encodings_[col]).fillna(np.nan)
        return X

# Note: The Pipeline needs to pass y to the encoder. Standard sklearn Pipeline does not pass y to individual transformers during transform() easily unless we use a wrapper or accept that target encoding inside a pipeline without access to y in transform is tricky.
# Standard practice for Target Encoding in a Pipeline without leakage is to use a CV-based encoder or accept that we fit on train only.
# In a cross-validation loop, we fit the pipeline on X_train, y_train. The TargetEncoder.fit receives y_train. This is safe from leakage *within* the fold.
# However, sklearn Pipeline's transform step on X_test will call encoder.transform(X_test), which uses the encodings_ learned from train. This is correct.

# 3. Scaling
scaler = RobustScaler()

# Combine steps
# We need to handle the fact that TargetEncoder needs y. 
# Standard sklearn Pipeline steps (X, y) -> transform(X) doesn't pass y to transform.
# But fit(X, y) DOES pass y. So TargetEncoder.fit(X_train, y_train) works.
# Then transform(X_test) uses the fitted encodings. This is the standard way to use target encoding in a pipeline without leakage (fit on train, transform on test).

preprocessor = Pipeline([
    ('imputer', CustomImputer(numerical_cols, categorical_cols)),
    ('encoder', TargetEncoder(categorical_cols, target=None)), # Target passed via fit
    ('scaler', scaler)
])

# Note: The TargetEncoder class above requires 'target' argument in init for signature compatibility but uses y from fit.
# We need to adjust the TargetEncoder to not require target in init if we want to be flexible, or just pass None.
# The class above uses self.target but doesn't really need it if it calculates from y in fit. 
# Let's refine the TargetEncoder to be safer.

class SafeTargetEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, cols, min_samples_leaf=5):
        self.cols = cols
        self.min_samples_leaf = min_samples_leaf
        self.encodings_ = {}

    def fit(self, X, y):
        y = np.asarray(y)
        if not np.issubdtype(y.dtype, np.number):
            unique_vals = np.unique(y)
            if len(unique_vals) == 2:
                y = (y == unique_vals[1]).astype(int)
            else:
                y = pd.Series(y).astype('category').cat.codes
        
        for col in self.cols:
            if col in X.columns:
                temp_df = pd.DataFrame({col: X[col], 'target': y})
                global_mean = temp_df['target'].mean()
                means = temp_df.groupby(col)['target'].mean()
                counts = temp_df.groupby(col)['target'].count()
                smoothed = (counts * means + self.min_samples_leaf * global_mean) / (counts + self.min_samples_leaf)
                self.encodings_[col] = smoothed.to_dict()
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.cols:
            if col in X.columns:
                X[col] = X[col].map(self.encodings_[col]).fillna(0.0) # Fill remaining NaNs with 0 or global mean
        return X

# Rebuild preprocessor with SafeTargetEncoder
preprocessor = Pipeline([
    ('imputer', CustomImputer(numerical_cols, categorical_cols)),
    ('encoder', SafeTargetEncoder(categorical_cols)),
    ('scaler', RobustScaler())
])

# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is included in the preprocessor pipeline above.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.ensemble import GradientBoostingClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
base = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', GradientBoostingClassifier(
        random_state=42
    ))
])

param_distributions = {
    'classifier__learning_rate': loguniform(1e-2, 0.2),
    'classifier__max_depth': randint(2, 8),
    'classifier__n_estimators': randint(100, 500)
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
if len(y) != 432 or _guard_counts != [180, 252]:
    raise RuntimeError(
        "ZMIANA ZADANIA: po wczytaniu danych jest " + str(len(y)) + " wierszy i liczności klas "
        + str(_guard_counts) + ", a dane wejściowe mają 432 wierszy i liczności [180, 252]. "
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
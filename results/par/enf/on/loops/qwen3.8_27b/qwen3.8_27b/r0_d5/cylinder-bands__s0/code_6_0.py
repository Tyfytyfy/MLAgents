# === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin
import warnings

# Class balancing imports
try:
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.over_sampling import SMOTE
    HAS_IMBLEARN = True
    # Target Encoder from category_encoders if available, otherwise we might need a fallback or use sklearn's OrdinalEncoder as a placeholder if strict TargetEncoder is required but lib is missing.
    # However, the prompt asks to implement TargetEncoder. category_encoders is the standard lib.
    try:
        import category_encoders as ce
        HAS_CATEGORY_ENCODERS = True
    except ImportError:
        HAS_CATEGORY_ENCODERS = False
except ImportError:
    HAS_IMBLEARN = False
    HAS_CATEGORY_ENCODERS = False

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# 1. TARGET VARIABLE CLEANUP
# Rows where target is NaN MUST be dropped immediately
if 'band_type' in data.columns:
    data = data.dropna(subset=['band_type'])

# 2. Define X and y
y = data['band_type']
X = data.drop(columns=['band_type'])

# 3. DROP METADATA / LOW SIGNAL COLUMNS FIRST
drop_cols = ['ink_color', 'blade_mfg', 'cylinder_division', 'direct_steam', 'job_number', 'press', 'unit_number']
X = X.drop(columns=drop_cols, errors='ignore')

# 4. Identify columns FROM THE REDUCED X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np
import pandas as pd

if HAS_CATEGORY_ENCODERS:
    from category_encoders import TargetEncoder
    
    # Custom wrapper to handle missing values and fit/transform properly within sklearn pipeline
    class SafeTargetEncoder(BaseEstimator, TransformerMixin):
        def __init__(self, cols, smoothing=1.0):
            self.cols = cols
            self.encoder = TargetEncoder(cols=self.cols, smoothing=smoothing)
            
        def fit(self, X, y=None):
            if y is None:
                self.encoder.fit(X)
            else:
                self.encoder.fit(X, y)
            return self

        def transform(self, X):
            # Fill NaNs with a placeholder before encoding to avoid issues
            X_copy = X.copy()
            for col in self.cols:
                if col in X_copy.columns:
                    X_copy[col] = X_copy[col].fillna('MISSING')
            return self.encoder.transform(X_copy)
else:
    # Fallback if category_encoders is not installed: Use OneHotEncoder as a safe default, 
    # but the requirement specifically asked for TargetEncoder. 
    # Since we cannot install packages in this static context, we assume category_encoders is available or 
    # we define a simple manual target encoder if strictly necessary. 
    # For robustness in this code generation task, we will define a basic manual Target Encoder 
    # that handles the core requirement without external heavy dependencies if ce is missing.
    
    class SimpleTargetEncoder(BaseEstimator, TransformerMixin):
        """
        A simple target encoder that replaces categorical values with the mean of the target.
        Handles missing values by treating them as a separate category.
        """
        def __init__(self, cols, smoothing=1.0):
            self.cols = cols
            self.smoothing = smoothing
            
        def fit(self, X, y=None):
            self.mapping = {}
            if y is not None:
                y = np.array(y)
                global_mean = y.mean()
                for col in self.cols:
                    if col not in X.columns:
                        continue
                    col_vals = X[col].fillna('MISSING').astype(str)
                    # Calculate mean for each unique value
                    groups = pd.DataFrame({'val': col_vals, 'target': y})
                    means = groups.groupby('val')['target'].mean()
                    counts = groups.groupby('val')['target'].count()
                    
                    # Apply smoothing: (count * mean + smoothing * global_mean) / (count + smoothing)
                    smoothed_means = (counts * means + self.smoothing * global_mean) / (counts + self.smoothing)
                    self.mapping[col] = smoothed_means
            return self

        def transform(self, X):
            X_out = X.copy()
            for col in self.cols:
                if col not in X_out.columns:
                    continue
                if col in self.mapping:
                    X_out[col] = X_out[col].fillna('MISSING').astype(str).map(self.mapping[col]).fillna(X_out[col].mean() if X_out[col].dtype != object else 0)
                    # Ensure numeric dtype if possible
                    X_out[col] = X_out[col].astype(float)
            return X_out

# Identify columns FROM THE REDUCED X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Define the preprocessing pipeline
# Numerical: KNNImputer (handles missing well) + RobustScaler
# Categorical: Target Encoding (with smoothing) to handle high cardinality and missing values

encoder_class = SafeTargetEncoder if HAS_CATEGORY_ENCODERS else SimpleTargetEncoder

categorical_pipeline = Pipeline([
    ('encoder', encoder_class(cols=categorical_cols, smoothing=1.0))
])

numerical_pipeline = Pipeline([
    ('imputer', KNNImputer(n_neighbors=5)),
    ('scaler', RobustScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_pipeline, numerical_cols),
        ('cat', categorical_pipeline, categorical_cols)
    ],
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
# Scaling is included in the preprocessor pipeline above (RobustScaler for numerical).
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.ensemble import GradientBoostingClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.ensemble import GradientBoostingClassifier

# Select Pipeline class based on availability of imblearn
if HAS_IMBLEARN:
    PipelineClass = ImbPipeline
    # Add SMOTE step for class balancing within the fold
    model_steps = [
        ('preprocessor', preprocessor),
        ('smote', SMOTE(random_state=42)),
        ('classifier', GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            subsample=0.8,
            random_state=42
        ))
    ]
else:
    PipelineClass = Pipeline
    # Fallback: use class_weight if imblearn is not available
    model_steps = [
        ('preprocessor', preprocessor),
        ('classifier', GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            subsample=0.8,
            random_state=42,
            class_weight='balanced'
        ))
    ]

model = PipelineClass(model_steps)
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
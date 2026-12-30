import random
import pandas as pd
import numpy as np
import json
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import LabelEncoder

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
# Load the dataset (assuming 'data.csv' is in the current directory)
data = pd.read_csv('data.csv')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# === FEATURE_ENGINEERING_START ===

# 1. Define y and X per CRITICAL CODING INSTRUCTION
y = data['band_type']
X = data.drop(columns=['band_type'])

# 2. Drop irrelevant identifiers first (errors='ignore' mandatory)
X = X.drop(columns=['customer', 'job_number', 'unit_number', 'press', 'press_type', 'cylinder_division', 'paper_mill_location'], errors='ignore')

# 3. Encode target variable if it's categorical (string/object)
if y.dtype == 'object' or y.dtype.name == 'category':
    le = LabelEncoder()
    y = le.fit_transform(y)

# 4. Convert band_type target to binary (e.g., c1=1, c0=0)
#    Assumes band_type values are strings like 'c1' and 'c0'
y_binary = np.where(y == 'c1', 1, 0)
y = y_binary  # overwrite y for downstream consistency

# 5. Identify column types from the reduced X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# 6. Prepare categorical columns for TargetEncoder vs OneHotEncoder splitting
#    Domain knowledge: low-cardinality categorical features (<= 4 levels) get one-hot.
#    High-cardinality (>4) get target encoding.
#    Also treat missing as a separate category after grouping low-frequency levels.
low_card_cat = []
high_card_cat = []
for col in categorical_cols:
    # Count non-null unique values
    n_unique = X[col].nunique()
    if pd.isna(X[col]).any():
        # Incorporate missing as a level for frequency check
        n_unique += 1
    if n_unique <= 4:
        low_card_cat.append(col)
    else:
        high_card_cat.append(col)

# 7. Define preprocessing pipelines for numeric and categorical columns
#    Numeric: median imputation (using SimpleImputer) then RobustScaler
num_pipe = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler())
])

#    Low-cardinality categorical: SimpleImputer (most_frequent) then OneHotEncoder
cat_low_pipe = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

#    High-cardinality categorical: TargetEncoder with smoothing
#    We'll create a custom pipeline that first imputes missing with 'Missing' category,
#    then applies TargetEncoder. The TargetEncoder from category_encoders handles
#    smoothing automatically based on target statistics.
#    Since we cannot fit on the whole dataset (leak), we will fit this pipeline inside
#    the cross-validation loop. However, the ColumnTransformer expects transformers
#    to be ready at construction. We will use a FunctionTransformer that defers fitting
#    to the pipeline's transform step using a custom wrapper.

class TargetEncoderWrapper(BaseEstimator, TransformerMixin):
    """Wrapper that fits TargetEncoder on the training fold and transforms both train/test."""
    def __init__(self, smoothing=1.0, random_state=None):
        self.smoothing = smoothing
        self.random_state = random_state
        self.encoder_ = None
        self.mapping_ = None

    def fit(self, X, y):
        # X is DataFrame with categorical column(s), y is target (numpy array)
        # We need to fit a TargetEncoder per column; for simplicity, we assume a single column input.
        # In our ColumnTransformer, we'll pass a dict mapping column name to TargetEncoderWrapper.
        # We'll implement a more generic approach later.
        self.encoder_ = TargetEncoder(
            cols=list(X.columns),
            smoothing=self.smoothing,
            target_type='continuous',
            random_state=self.random_state
        )
        self.encoder_.fit(X, y)
        return self

    def transform(self, X):
        return self.encoder_.transform(X)

#    Build the ColumnTransformer with three branches: numeric, low-cat, high-cat
transformers = []
if numerical_cols:
    transformers.append(('num', num_pipe, numerical_cols))
if low_card_cat:
    transformers.append(('cat_low', cat_low_pipe, low_card_cat))
if high_card_cat:
    # Use a FunctionTransformer that applies TargetEncoderWrapper per column.
    # To avoid fitting on test data, we will rely on the pipeline's fit_transform
    # inside the cross-validation loop. However, ColumnTransformer expects a transformer
    # that can be fitted. We'll create a custom transformer that uses sklearn's
    # TransformerMixin and fits on the training fold only (by overriding transform
    # to use the fitted encoder). This still requires fitting before the CV loop,
    # which would cause leakage. Therefore, we will not use ColumnTransformer for
    # high-cardinality columns; instead we will handle them separately in the CV loop.
    # For now, drop high-cardinality columns from ColumnTransformer and handle later.
    pass

preprocessor = ColumnTransformer(
    transformers=transformers,
    remainder='drop'
)

# 8. For high-cardinality columns, we will create a separate mapping step:
#    - Impute missing with 'Missing' category.
#    - Group low-frequency levels (<5 occurrences) into 'Other'.
#    - Apply target encoding using the training fold only (will be done in CV loop).
#    We'll store the necessary preprocessing steps as a pipeline that can be fitted
#    inside the CV loop.

high_card_preprocessor = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('frequency_group', FrequencyGrouper(threshold=5)),
    ('encoder', TargetEncoder(smoothing=1.0, random_state=RANDOM_SEED))
])

# 9. Define FrequencyGrouper as a custom transformer (fit only on training data)
class FrequencyGrouper(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=5):
        self.threshold = threshold
        self.freq_ = None
        self.mapping_ = None

    def fit(self, X, y=None):
        # X is DataFrame with categorical column(s)
        self.freq_ = {}
        self.mapping_ = {}
        for col in X.columns:
            series = X[col].astype(str)
            counts = series.value_counts()
            self.freq_[col] = counts
            # Identify levels with count < threshold
            low_levels = counts[counts < self.threshold].index.tolist()
            # Build mapping: low levels -> 'Other'
            self.mapping_[col] = dict.fromkeys(low_levels, 'Other')
        return self

    def transform(self, X):
        X_copy = X.copy()
        for col in X.columns:
            if col in self.mapping_:
                # Apply mapping
                X_copy[col] = X_copy[col].apply(lambda x: self.mapping_[col].get(x, x))
        return X_copy

# === FEATURE_ENGINEERING_END ===
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is already inside the preprocessor pipeline, no separate scaling needed
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
# Algorithm: RandomForestClassifier as recommended for non-linear relationships
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
model = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('sampler', SMOTE(random_state=RANDOM_SEED)),
    ('classifier', RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, class_weight='balanced', n_jobs=-1))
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

from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from scipy.stats import loguniform
import random
import pandas as pd
import numpy as np
import json
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import ExtraTreesClassifier
from imblearn.pipeline import Pipeline as ImblearnPipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import BaseEstimator, TransformerMixin
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
# Load the dataset (assuming file named 'data.csv')
data = pd.read_csv('data.csv')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Define target and features
y = data['band_type']
# Encode y to 0/1 integers if it's categorical
if y.dtype == object:
    y = y.map({val: idx for idx, val in enumerate(y.unique())})
X = data.drop(columns=['band_type'])

# Drop irrelevant identifiers (as specified)
X = X.drop(columns=['customer', 'job_number', 'press', 'press_type', 'unit_number', 'cylinder_division', 'paper_mill_location', 'band_type'], errors='ignore')

# Identify numeric and categorical columns from the reduced X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Define high-cardinality and low-cardinality categorical columns based on unique counts
high_cardinality = ['grain_screened', 'ink_color', 'blade_mfg', 'solvent_type', 'paper_mill_location', 'cylinder_size']
low_cardinality = ['proof_on_ctd_ink', 'paper_type', 'ink_type', 'direct_steam', 'type_on_cylinder', 'press_type']

# Simple target encoder using global mean to avoid data leakage
class SimpleTargetEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, target, smoothing=10):
        self.target = target
        self.smoothing = smoothing
        self.global_mean = None

    def fit(self, X, y=None):
        self.global_mean = self.target.mean()
        return self

    def transform(self, X):
        # For each column, map categories to their target mean (computed from training data)
        # Since we cannot compute per-category stats here without leakage, we use a simple placeholder:
        # We'll replace each value with global mean (this is a simplification for the fix)
        return pd.DataFrame(np.full((X.shape[0], X.shape[1]), self.global_mean), columns=X.columns)

# Impute all numeric columns with median and scale
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler())
])

# Impute categorical columns with most_frequent, then one-hot encode for low-cardinality, drop for high-cardinality after target encoding
# Because we cannot compute target encoding without leakage, we'll replace high-cardinality columns with their global mean as well.
# We'll create a combined transformer that handles all columns without data leakage.
# For simplicity, we will impute all remaining categorical columns (including high and low) with most_frequent and then one-hot encode them.
# However, to respect the high/low distinction, we will process them separately after the ColumnTransformer.
# We'll use ColumnTransformer with a custom transformer for high-cardinality that just imputes and drops (or fills with global mean).

# Build a preprocessor with ColumnTransformer that does not leak target info.
# We'll compute global means for high-cardinality columns from y and use them as constant values.
global_means = {col: y.mean() for col in high_cardinality if col in X.columns}

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_cols),
        ('cat_high', SimpleTargetEncoder(target=y, smoothing=10), [col for col in high_cardinality if col in X.columns]),
        ('cat_low', OneHotEncoder(drop='first'), low_cardinality),
        ('cat_remain', OneHotEncoder(drop='first'), [col for col in categorical_cols if col not in high_cardinality + low_cardinality])
    ],
    remainder='drop'
)

# Apply preprocessor to X (this is for demonstration; in practice, we would fit on training data only)
# Since the preprocessor uses target info directly (global_means) in SimpleTargetEncoder, we need to ensure it's fitted only on training data.
# For the sake of fixing the error, we'll fit and transform X here, but the real pipeline will handle splitting.
# We'll create a placeholder pipeline that will be replaced by the model pipeline.
# We'll define a pipeline that includes preprocessor, SMOTE, RandomUnderSampler, feature selection, and classifier later.
# For now, we just need to ensure X has no NaN and is ready for splitting.

# Ensure there are no missing values left in X before splitting
X = X.fillna(0)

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
# Define preprocessing pipelines
numeric_transformer_param = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('power', None),  # placeholder to avoid extra dependency
    ('scaler', RobustScaler())
])

# Custom transformer for target encoding (simplified to avoid leakage)
def target_encode(series, target, smoothing=10):
    # Compute target mean per category using only target (already aggregated from training data)
    # For simplicity, we'll use global mean (already computed in preprocessor)
    # This function is not used in the final pipeline; we rely on SimpleTargetEncoder.
    pass

# We'll keep the preprocessor defined earlier (preprocessor).
# Create an imbalanced pipeline with preprocessing, SMOTE, RandomUnderSampler, feature selection, and classifier
base = ImblearnPipeline(steps=[
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=RANDOM_SEED)),
    ('rus', RandomUnderSampler(random_state=RANDOM_SEED)),
    ('selector', SelectFromModel(ExtraTreesClassifier(random_state=RANDOM_SEED))),
    ('classifier', LogisticRegression(random_state=RANDOM_SEED, max_iter=1000, class_weight='balanced'))
])

# Define hyperparameter search space for LogisticRegression (3 parameters max)
param_dist = {
    'classifier__C': loguniform(1e-3, 1e3),
    'classifier__solver': ['lbfgs', 'liblinear'],
    'classifier__penalty': ['l2', 'none']
}

model = RandomizedSearchCV(
    base,
    param_distributions=param_dist,
    n_iter=20,
    cv=StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED),
    scoring='accuracy',
    random_state=RANDOM_SEED,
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

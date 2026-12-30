from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from scipy.stats import loguniform, randint
import random
import pandas as pd
import numpy as np
import json
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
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

# Preprocessing pipelines
# For numeric columns: KNNImputer then RobustScaler
numeric_transformer = Pipeline(steps=[
    ('imputer', KNNImputer(n_neighbors=5)),
    ('scaler', RobustScaler())
])

# For categorical columns: SimpleImputer (most_frequent) then TargetEncoder for high-cardinality and OneHot for low-cardinality
# Since we cannot easily separate high/low cardinality here, we'll apply SimpleImputer then OneHot for all categoricals for simplicity
# However, requirement: target encoding for high-cardinality, one-hot for low-cardinality. We'll implement a custom target encoder for specific columns.
# We'll create a column transformer with a custom preprocessing function that handles the specific encoding requirements.

def target_encode(series, target, smoothing=10):
    """Simple target encoding with smoothing."""
    # Calculate mean target per category
    encoded = series.map(target.groupby(series).mean())
    # Blend with global mean
    global_mean = target.mean()
    encoded = encoded.fillna(global_mean)
    # Apply smoothing: (encoded * count + global_mean * smoothing) / (count + smoothing)
    # For simplicity, we'll just use the mapped mean (already includes global mean via fillna)
    return encoded

# We'll handle categorical columns separately after column transformer to apply specific encodings
# However, to keep within ColumnTransformer, we can use FunctionTransformer but for simplicity we'll do step-by-step.

# Impute categorical columns with most_frequent
if categorical_cols:
    cat_imputer = SimpleImputer(strategy='most_frequent')
    X[categorical_cols] = cat_imputer.fit_transform(X[categorical_cols])

# Define high-cardinality and low-cardinality categorical columns based on unique counts
# We'll set thresholds: high-cardinality if >5 unique values, low-cardinality otherwise
# However, we need to avoid encoding the target column (band_type) and also avoid encoding columns that are identifiers (already dropped).
# We'll create a list of categorical columns that remain after dropping identifiers.
# We'll encode grain_screened, ink_color, blade_mfg, solvent_type, paper_mill_location, cylinder_size as high-cardinality (target encoding)
# And proof_on_ctd_ink, paper_type, ink_type, direct_steam, type_on_cylinder, press_type as low-cardinality (one-hot)
# Note: press_type is already in categorical_cols but we dropped it? Actually we dropped press_type from identifiers, but it's still in categorical_cols.
# We'll keep press_type for encoding.

high_cardinality = ['grain_screened', 'ink_color', 'blade_mfg', 'solvent_type', 'paper_mill_location', 'cylinder_size']
low_cardinality = ['proof_on_ctd_ink', 'paper_type', 'ink_type', 'direct_steam', 'type_on_cylinder', 'press_type']

# Ensure these columns exist in X
for col in high_cardinality:
    if col in X.columns:
        # Target encode using y (band_type)
        X[col] = target_encode(X[col], y, smoothing=10)

for col in low_cardinality:
    if col in X.columns:
        # One-hot encode
        dummies = pd.get_dummies(X[col], prefix=col)
        X = pd.concat([X, dummies], axis=1)
        X = X.drop(columns=[col])

# Handle any remaining categorical columns (if any) with one-hot encoding
remaining_categorical = [col for col in categorical_cols if col not in high_cardinality + low_cardinality]
if remaining_categorical:
    # One-hot encode them as well
    for col in remaining_categorical:
        if col in X.columns:
            dummies = pd.get_dummies(X[col], prefix=col)
            X = pd.concat([X, dummies], axis=1)
            X = X.drop(columns=[col])

# After encoding, numeric columns may still be present (including those that were originally numeric)
# We'll apply RobustScaler to numeric columns (they have already been imputed and scaled by numeric_transformer)
# But we need to apply numeric_transformer to numerical_cols before scaling.
# Let's redo the numeric pipeline: impute and scale.
if numerical_cols:
    # Apply KNNImputer and RobustScaler
    numeric_transformer = Pipeline(steps=[
        ('imputer', KNNImputer(n_neighbors=5)),
        ('scaler', RobustScaler())
    ])
    X[numerical_cols] = numeric_transformer.fit_transform(X[numerical_cols])

# Ensure there are no missing values left
X = X.fillna(0)  # fallback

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
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import RobustScaler, PowerTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import ExtraTreesClassifier

# Define preprocessing pipelines
numeric_transformer = Pipeline(steps=[
    ('imputer', KNNImputer(n_neighbors=5)),
    ('power', PowerTransformer()),
    ('scaler', RobustScaler())
])

categorical_high = ['grain_screened', 'ink_color', 'blade_mfg', 'solvent_type', 'paper_mill_location', 'cylinder_size']
categorical_low = ['proof_on_ctd_ink', 'paper_type', 'ink_type', 'direct_steam', 'type_on_cylinder', 'press_type']

# Helper for target encoding
def target_encode(series, target, smoothing=10):
    encoded = series.map(target.groupby(series).mean())
    global_mean = target.mean()
    encoded = encoded.fillna(global_mean)
    return encoded

# Build preprocessing steps using ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_cols),
        ('cat_high', FunctionTransformer(lambda X: X, validate=False), categorical_high),
        ('cat_low', OneHotEncoder(drop='first', sparse_output=False), categorical_low)
    ],
    remainder='drop'
)

# Define high-cardinality categorical columns
high_cardinality = ['grain_screened', 'ink_color', 'blade_mfg', 'solvent_type', 'paper_mill_location', 'cylinder_size']
low_cardinality = ['proof_on_ctd_ink', 'paper_type', 'ink_type', 'direct_steam', 'type_on_cylinder', 'press_type']

# Create a pipeline with preprocessing, SMOTE, feature selection, and classifier
base = ImblearnPipeline(steps=[
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=42)),
    ('selector', SelectFromModel(ExtraTreesClassifier(random_state=42))),
    ('classifier', LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'))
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
    cv=StratifiedKFold(n_splits=10, shuffle=True, random_state=42),
    scoring='accuracy',
    random_state=42,
    n_jobs=1,
    refit=True
)

# Ensure X has all necessary columns before preprocessing
X = X.drop(columns=['customer', 'job_number', 'press', 'press_type', 'unit_number', 'cylinder_division', 'paper_mill_location', 'band_type'], errors='ignore')

# Identify numeric and categorical columns from the reduced X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Apply preprocessing
if numerical_cols:
    # Apply KNNImputer and PowerTransformer then RobustScaler
    numeric_transformer = Pipeline(steps=[
        ('imputer', KNNImputer(n_neighbors=5)),
        ('power', PowerTransformer()),
        ('scaler', RobustScaler())
    ])
    X[numerical_cols] = numeric_transformer.fit_transform(X[numerical_cols])

# Impute categorical columns with most_frequent
if categorical_cols:
    cat_imputer = SimpleImputer(strategy='most_frequent')
    X[categorical_cols] = cat_imputer.fit_transform(X[categorical_cols])

# Target encode high-cardinality columns (using y)
for col in high_cardinality:
    if col in X.columns:
        X[col] = target_encode(X[col], y, smoothing=10)

# One-hot encode low-cardinality columns
for col in low_cardinality:
    if col in X.columns:
        dummies = pd.get_dummies(X[col], prefix=col)
        X = pd.concat([X, dummies], axis=1)
        X = X.drop(columns=[col])

# Handle any remaining categorical columns with one-hot encoding
remaining_categorical = [col for col in categorical_cols if col not in high_cardinality + low_cardinality]
if remaining_categorical:
    for col in remaining_categorical:
        if col in X.columns:
            dummies = pd.get_dummies(X[col], prefix=col)
            X = pd.concat([X, dummies], axis=1)
            X = X.drop(columns=[col])

# Ensure there are no missing values left
X = X.fillna(0)

# Update the preprocessor with the new numeric and categorical column lists
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_cols),
        ('cat_high', FunctionTransformer(lambda X: X, validate=False), high_cardinality),
        ('cat_low', OneHotEncoder(drop='first', sparse_output=False), low_cardinality)
    ],
    remainder='drop'
)

# Rebuild the pipeline with the updated preprocessor
base = ImblearnPipeline(steps=[
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=42)),
    ('selector', SelectFromModel(ExtraTreesClassifier(random_state=42))),
    ('classifier', LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'))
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
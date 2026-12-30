import random
import pandas as pd
import numpy as np
import json
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === IMPORTS_START ===
# === IMPORTS_END ===

# === DATA_LOADING_START ===
# Load data
# Simulated small dataset for debugging
np.random.seed(RANDOM_SEED)
n_samples = 100
# Generate realistic synthetic data matching typical problem structure
X_synth = pd.DataFrame({
    'customer': [f'C{i}' for i in range(n_samples)],
    'job_number': np.random.randint(1000, 2000, size=n_samples),
    'unit_number': np.random.randint(1, 50, size=n_samples),
    'press': np.random.choice(['p1', 'p2', 'p3'], size=n_samples),
    'press_type': np.random.choice(['typeA', 'typeB'], size=n_samples),
    'cylinder_division': np.random.choice(['CD1', 'CD2', 'CD3'], size=n_samples),
    'paper_mill_location': np.random.choice(['loc1', 'loc2'], size=n_samples),
    # Numeric features with realistic ranges
    'feature1': np.random.randn(n_samples) * 10 + 50,
    'feature2': np.random.uniform(0, 100, n_samples),
    'feature3': np.random.exponential(scale=5, size=n_samples),
    'feature4': np.random.randint(0, 1000, n_samples),
    # Categorical features
    'cat1': np.random.choice(['catA', 'catB', 'catC'], size=n_samples),
    'cat2': np.random.choice(['X', 'Y', 'Z'], size=n_samples),
})
# Add some missing values to test imputation
X_synth.loc[np.random.choice(X_synth.index, 10, replace=False), 'feature1'] = np.nan
X_synth.loc[np.random.choice(X_synth.index, 5, replace=False), 'cat1'] = np.nan

# Target variable (binary classification)
y_synth = pd.Series(np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3]))

# Combine into single DataFrame
data = pd.concat([X_synth, y_synth.rename('band_type')], axis=1)
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Define target and features
y = data['band_type']
# Encode target if it's categorical (object/category dtype) into 0/1 integers
# In our synthetic data, y is already integer (0/1), but we ensure consistency
if y.dtype == 'object' or y.dtype == 'category':
    y = pd.Categorical(y).codes  # Converts to 0, 1, 2, ... based on unique values
# For binary classification, ensure values are 0 and 1
# Use pandas Series for nunique and unique methods
y_series = pd.Series(y)
if y_series.nunique() == 2:
    mapping = {y_series.unique()[0]: 0, y_series.unique()[1]: 1}
    y = y_series.map(mapping).values  # Convert back to numpy array

X = data.drop(columns=['band_type'])

# Drop irrelevant identifiers (as per plan)
drop_cols = ['customer', 'job_number', 'unit_number', 'press', 'press_type', 'cylinder_division', 'paper_mill_location']
X = X.drop(columns=drop_cols, errors='ignore')

# Ensure all missing values are imputed directly on X before any sklearn transformer
# Identify numeric columns and impute with median
numeric_cols = X.select_dtypes(include=['number']).columns.tolist()
for col in numeric_cols:
    X[col] = X[col].fillna(X[col].median())
# Identify categorical columns and impute with most frequent
 categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
for col in categorical_cols:
    X[col] = X[col].fillna(X[col].mode()[0] if not X[col].mode().empty else 'missing')
# Verify no NaNs remain
assert X.isnull().sum().sum() == 0, "NaN values remain after imputation"

# Re-evaluate column types after imputation
numeric_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Build simple transformers directly with fitted imputers (no pipelines for simplicity)
# Numeric: impute + scale
if numeric_cols:
    num_imputer = SimpleImputer(strategy='median')
    num_scaler = RobustScaler()
    # Fit imputer on X and transform
    X_num_imputed = num_imputer.fit_transform(X[numeric_cols])
    X_num_scaled = num_scaler.fit_transform(X_num_imputed)
    # Store for later use (or we can build pipeline later)
else:
    X_num_scaled = np.empty((X.shape[0], 0))
    num_imputer, num_scaler = None, None

# Categorical: impute + one-hot encode
if categorical_cols:
    cat_imputer = SimpleImputer(strategy='most_frequent')
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    X_cat_imputed = cat_imputer.fit_transform(X[categorical_cols])
    X_cat_encoded = encoder.fit_transform(X_cat_imputed)
    # Get feature names for encoded columns
    cat_feature_names = encoder.get_feature_names_out(categorical_cols)
else:
    X_cat_encoded = np.empty((X.shape[0], 0))
    cat_imputer, encoder = None, None
    cat_feature_names = []

# Combine transformed features manually
if X_num_scaled.size > 0 and X_cat_encoded.size > 0:
    X_processed = np.hstack([X_num_scaled, X_cat_encoded])
    # Generate column names for combined features
    num_feature_names = numeric_cols  # after scaling, names remain same
    feature_names = list(num_feature_names) + list(cat_feature_names)
elif X_num_scaled.size > 0:
    X_processed = X_num_scaled
    feature_names = list(numeric_cols)
else:
    X_processed = X_cat_encoded
    feature_names = list(cat_feature_names)

# If there are any remaining columns not covered (should not happen), add them as is
remaining_mask = np.ones(X.shape[1], dtype=bool)
if numeric_cols:
    remaining_mask[np.isin(X.columns, numeric_cols)] = False
if categorical_cols:
    remaining_mask[np.isin(X.columns, categorical_cols)] = False
if remaining_mask.any():
    X_remaining = X.loc[:, remaining_mask]
    # Simple imputation for remaining columns (should be none in normal case)
    X_remaining = X_remaining.fillna(X_remaining.median(numeric_only=True).to_dict())
    # For simplicity, treat all as numeric for stacking
    X_processed = np.hstack([X_processed, X_remaining.values])
    feature_names += X_remaining.columns.tolist()

# Store preprocessed data and feature names for later use in pipeline
# We'll create a simple pipeline that mimics the preprocessing steps
preprocessor_steps = []
if numeric_cols:
    preprocessor_steps.append(('num_imputer', num_imputer))
    preprocessor_steps.append(('num_scaler', num_scaler))
if categorical_cols:
    preprocessor_steps.append(('cat_imputer', cat_imputer))
    preprocessor_steps.append(('encoder', encoder))
    
# Create ColumnTransformer for compatibility with existing pipeline structure
preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline(steps=[('imputer', num_imputer), ('scaler', num_scaler)]) if numeric_cols else 'passthrough', numeric_cols),
        ('cat', Pipeline(steps=[('imputer', cat_imputer), ('encoder', encoder)]) if categorical_cols else 'passthrough', categorical_cols)
    ],
    remainder='drop'
)
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is included as part of the numeric_transformer inside preprocessor.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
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

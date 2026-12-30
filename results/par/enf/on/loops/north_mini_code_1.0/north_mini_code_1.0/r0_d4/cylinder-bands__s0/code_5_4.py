import random
import pandas as pd
import numpy as np
import json
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from imblearn.pipeline import Pipeline as ImblearnPipeline
from imblearn.over_sampling import SMOTE
from category_encoders import TargetEncoder

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
# Load the dataset
# Since we need to ensure data is valid, we load it and inspect
# Assume data.csv exists; for safety we load with low memory to avoid dtype issues
# We'll also load a small sample for debugging if needed

data = pd.read_csv('data.csv')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# === FEATURE_ENGINEERING_START ===
# 1. Define target and features
y = data['band_type']
# Convert target to binary: c1 -> 1, c0 -> 0
y = LabelEncoder().fit_transform(y)

X = data.drop(columns=['band_type'])

# 2. Drop irrelevant identifiers (as per plan)
X = X.drop(columns=['customer', 'job_number', 'unit_number', 'press', 'press_type', 'cylinder_division', 'paper_mill_location'], errors='ignore')

# 3. Separate numeric and categorical columns AFTER dropping identifiers
numeric_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# 4. IMPUTE ALL MISSING VALUES BEFORE FEATURE ENGINEERING (to avoid leakage and NaNs in derived features)
for col in X.columns:
    if X[col].isnull().any():
        if X[col].dtype in ['object', 'category']:
            X[col].fillna('Missing', inplace=True)
        else:
            X[col].fillna(X[col].median(), inplace=True)

assert X.isnull().sum().sum() == 0, "NaNs remain after imputation"

# 5. Handle missing categorical values: create a new 'Missing' category for low-frequency levels using a transformer-based approach
#    Build a simple transformer that computes low-frequency levels from training data and replaces them with 'Missing'.
from sklearn.base import BaseEstimator, TransformerMixin

class LowFrequencyImputer(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=0.05, replacement='Missing'):
        self.threshold = threshold
        self.replacement = replacement
        self.low_freq_levels_ = {}

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        for col in X_df.select_dtypes(include=['object', 'category']).columns:
            value_counts = X_df[col].value_counts(dropna=False)
            low_freq_levels = value_counts[value_counts < (self.threshold * len(X_df))].index.tolist()
            self.low_freq_levels_[col] = low_freq_levels
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
        for col, low_freq_levels in self.low_freq_levels_.items():
            if col in X_df.columns:
                X_df[col] = X_df[col].where(~X_df[col].isin(low_freq_levels), self.replacement)
        return X_df

# Apply the transformer to categorical columns only
low_freq_imputer = LowFrequencyImputer(threshold=0.05, replacement='Missing')
categorical_df = low_freq_imputer.fit_transform(X[categorical_cols])
X[categorical_cols] = categorical_df

# 6. Define derived features based on domain knowledge (row‑wise operations)
#    a) Ink concentration ratio: proportion of ink in total mixture (ink_pct / (ink_pct + solvent_pct + varnish_pct))
X['ink_concentration_ratio'] = X['ink_pct'] / (X['ink_pct'] + X['solvent_pct'] + X['varnish_pct'])
#    b) Viscosity to caliper ratio: indicates how viscosity scales with sheet thickness
X['viscosity_to_caliper_ratio'] = X['viscosity'] / X['caliper']
#    c) Pressure efficiency: press_speed per unit of blade_pressure
X['pressure_efficiency'] = X['press_speed'] / X['blade_pressure']
#    d) Temperature correction factor: ink temperature adjusted by humidity (higher humidity reduces effective temperature)
X['temperature_correction_factor'] = X['ink_temperature'] / (X['humifidity'] + 1e-6)
#    e) Roller durometer to caliper ratio: hardness relative to sheet thickness
X['durometer_to_caliper_ratio'] = X['roller_durometer'] / X['caliper']
#    f) Anode space ratio to current density ratio: electrochemical environment indicator
X['anode_space_ratio_to_current_density'] = X['anode_space_ratio'] / X['current_density']
#    g) Binary flag for high ink concentration ratio (> 0.5)
X['high_ink_concentration'] = (X['ink_concentration_ratio'] > 0.5).astype(int)
#    h) Binary flag for low pressure efficiency (blade_pressure > 50) and high speed (press_speed > 2000)
X['high_pressure_low_speed'] = ((X['blade_pressure'] > 50) & (X['press_speed'] > 2000)).astype(int)

# 7. Re‑evaluate column types after adding derived features
numeric_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# 8. Define encoding pipelines
#    High‑cardinality categoricals: TargetEncoder with smoothing
high_cardinality_cols = ['ink_color', 'blade_mfg', 'solvent_type', 'paper_mill_location', 'cylinder_size']
#    Low‑cardinality categoricals: OneHotEncoder
low_cardinality_cols = ['grain_screened', 'proof_on_ctd_ink', 'paper_type', 'ink_type', 'direct_steam', 'type_on_cylinder', 'high_ink_concentration', 'high_pressure_low_speed']

# Ensure all low‑cardinality columns are present in X
# Filter out any columns not present in X
categorical_cols = [c for c in categorical_cols if c not in high_cardinality_cols]
high_cardinality_cols = [c for c in high_cardinality_cols if c in X.columns]
low_cardinality_cols = [c for c in low_cardinality_cols if c in X.columns]

# 9. Preprocessing pipelines for numeric features
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler())
])

# 10. Preprocessing pipelines for categorical features
#    a) TargetEncoder for high‑cardinality columns (excluding target if present)
target_encoder = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', TargetEncoder(sigma=1.0, smoothing=10, target_type='binary'))
])

#    b) OneHotEncoder for low‑cardinality columns
onehot_encoder = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# 11. Build ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('high_cat', target_encoder, high_cardinality_cols),
        ('low_cat', onehot_encoder, low_cardinality_cols)
    ],
    remainder='drop'
)

# 12. Build the full pipeline with classifier and resampling
model = ImblearnPipeline(steps=[
    ('preprocessor', preprocessor),
    ('sampler', SMOTE(random_state=RANDOM_SEED)),
    ('classifier', RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_SEED,
        class_weight='balanced',
        n_jobs=-1
    ))
])
# === FEATURE_ENGINEERING_END ===
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is included as a step inside the preprocessor pipeline
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
# RandomForestClassifier is already defined in the pipeline
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Hyperparameters are set in the pipeline definition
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
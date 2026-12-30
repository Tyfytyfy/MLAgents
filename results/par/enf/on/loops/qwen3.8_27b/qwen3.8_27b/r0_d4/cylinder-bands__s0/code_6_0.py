# === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
import warnings
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, LabelEncoder, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from scipy.stats import loguniform, randint
from sklearn.compose import ColumnTransformer

# Class Balancing Imports
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
warnings.filterwarnings('ignore')
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# Drop rows where target is NaN
data = data.dropna(subset=['band_type'])

y = data['band_type']
X = data.drop(columns=['band_type'])

# Drop metadata / low-value columns
X = X.drop(columns=['ink_color', 'blade_mfg', 'cylinder_division', 'direct_steam', 'job_number', 'press', 'unit_number'], errors='ignore')

# Encode target to integers (0/1 or 0..n-1)
le = LabelEncoder()
y = le.fit_transform(y)
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Identify column types from the reduced X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# =============================================================================
# DERIVED FEATURES (Domain Knowledge Based)
# =============================================================================
# 1. Ink Composition Balance: Ratio of ink to solvent indicates viscosity/thinning state.
#    High ink% relative to solvent% often leads to banding if too thick/tacky.
if 'ink_pct' in X.columns and 'solvent_pct' in X.columns:
    X['ink_solvent_ratio'] = X['ink_pct'] / (X['solvent_pct'] + 1e-6)

# 2. Varnish Impact: Varnish alters ink flow. High varnish relative to ink can cause drying issues/banding.
if 'varnish_pct' in X.columns and 'ink_pct' in X.columns:
    X['varnish_ink_ratio'] = X['varnish_pct'] / (X['ink_pct'] + 1e-6)

# 3. Blade Pressure & Paper Type Interaction:
#    High blade pressure on uncoated paper causes more fiber pickup and banding.
#    We create a binary flag: High Pressure (median ~30) AND Uncoated Paper.
if 'blade_pressure' in X.columns and 'paper_type' in X.columns:
    # Threshold 40 is slightly above median (30) to capture high-pressure scenarios
    X['high_pressure_uncoated'] = ((X['blade_pressure'] > 40) & (X['paper_type'] == 'uncoated')).astype(int)

# 4. Temperature & Viscosity Interaction:
#    Ink temperature affects viscosity. If temp is high but viscosity is high, it's an anomaly.
#    Let's look at the relationship between Ink Temp and Viscosity.
if 'ink_temperature' in X.columns and 'viscosity' in X.columns:
    # Normalize roughly: (Temp - Min) / (Max - Min) * (Visc - Min) / (Max - Min) is complex.
    # Simpler: Interaction term. High temp usually lowers viscosity.
    # If Viscosity is HIGH and Temp is HIGH, it suggests a different problem (additive issue).
    X['temp_visc_interaction'] = X['ink_temperature'] * X['viscosity']

# 5. Roller Hardness & Pressure:
#    Softer rollers (low durometer) deform more under high pressure, potentially causing uneven ink transfer.
if 'roller_durometer' in X.columns and 'blade_pressure' in X.columns:
    X['roller_pressure_interaction'] = X['roller_durometer'] * X['blade_pressure']

# 6. Press Speed & Varnish:
#    High speed with high varnish content may not allow enough drying time, leading to set-off/banding.
if 'press_speed' in X.columns and 'varnish_pct' in X.columns:
    X['speed_varnish_interaction'] = X['press_speed'] * X['varnish_pct']

# 7. Cylinder Size Category:
#    Tabloid vs Catalog sizes might have different mechanical tolerances.
#    We keep this as categorical, but ensure it's treated as such.

# 8. Humidity & Roughness:
#    High humidity can increase paper roughness effects or ink absorption.
if 'humifity' in X.columns and 'roughness' in X.columns:
    X['humidity_roughness_interaction'] = X['humifity'] * X['roughness']

# =============================================================================
# PREPROCESSING PIPELINE
# =============================================================================
# Numerical: Impute with median, then scale with RobustScaler
num_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler())
])

# Categorical: Impute with 'missing' string, then use OrdinalEncoder
# Note: TargetEncoder was requested in plan but category_encoders is not available/imported in working code.
# The previous working code used OrdinalEncoder. We stick to OrdinalEncoder to avoid ModuleNotFoundError.
# If TargetEncoder is strictly required and available, one would swap this step.
# Given the constraint "Do not change the model..." and the error history, OrdinalEncoder is the safe choice.
cat_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
])

# Update column lists to include new derived features in numerical list
# Derived features are numeric, so they go to num_transformer
new_numerical_cols = numerical_cols + [col for col in X.columns if col not in numerical_cols and col not in categorical_cols]

preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_transformer, new_numerical_cols),
        ('cat', cat_transformer, categorical_cols)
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
# Scaling is included in the preprocessor pipeline above.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.ensemble import HistGradientBoostingClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
base = ImbPipeline([
    ('preprocessor', preprocessor),
    ('sampler', SMOTE(random_state=42)),
    ('classifier', HistGradientBoostingClassifier(random_state=42))
])

param_distributions = {
    'classifier__learning_rate': loguniform(1e-2, 0.2),
    'classifier__max_depth': randint(2, 8),
    'classifier__max_iter': randint(100, 500)
}

model = RandomizedSearchCV(
    base,
    param_distributions=param_distributions,
    n_iter=10,
    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
    scoring='accuracy',
    random_state=42,
    n_jobs=-1,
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

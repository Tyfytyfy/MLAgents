import random
import pandas as pd
import numpy as np
import json
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
# Load the dataset
data = pd.read_csv('data.csv')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# === FEATURE_ENGINEERING_START ===
# Define the target
y_raw = data['band_type']
if y_raw.dtype == object or y_raw.dtype.name == 'category':
    le = LabelEncoder()
    y = pd.Series(le.fit_transform(y_raw), index=y_raw.index)
else:
    y = y_raw.copy()

# Drop target from features
X = data.drop(columns=['band_type'])

# Drop irrelevant identifiers as per MANDATORY DROP RULE
X = X.drop(columns=['customer', 'job_number', 'press', 'press_type', 'unit_number', 'cylinder_division', 'paper_mill_location', 'band_type'], errors='ignore')

# --- Domain-driven derived features ---
# 1. Ink concentration ratio: ink_pct / (ink_pct + solvent_pct + wax) – captures ink formulation balance
X['ink_concentration_ratio'] = X['ink_pct'] / (X['ink_pct'] + X['solvent_pct'] + X['wax'])
# 2. Steam efficiency: direct_steam (yes=1/no=0) * press_speed – measures steam usage impact on speed
X['direct_steam_indicator'] = X['direct_steam'].map({'yes': 1, 'no': 0})
X['steam_efficiency'] = X['direct_steam_indicator'] * X['press_speed']
# 3. Temperature‑viscosity interaction: ink_temperature * viscosity – high temp may reduce viscosity
X['temp_viscosity_interaction'] = X['ink_temperature'] * X['viscosity']
# 4. Roller durometer vs hardness: roller_durometer / caliper – hardness relative to film thickness
X['roller_hardness_ratio'] = X['roller_durometer'] / X['caliper']
# 5. Anode space ratio vs current density: anode_space_ratio * current_density / 1000 – electrochemical loading
X['anode_electrochemical_load'] = X['anode_space_ratio'] * X['current_density'] / 1000
# 6. ESA voltage vs amperage: ESA_Voltage * ESA_Amperage – total electrical energy input
X['esa_energy_input'] = X['ESA_Voltage'] * X['ESA_Amperage']
# . Proof‑cut vs caliper ratio: proof_cut / caliper – quality of cutting relative to film thickness
X['proof_cut_to_caliper_ratio'] = X['proof_cut'] / X['caliper']
# 8. Paper mill location impact: humifidity (typo) + plating_tank – environmental factor composite
X['environmental_factor'] = X['humifidity'] + X['plating_tank']
# 9. Hardener vs wax proportion: hardener / (hardener + wax) – curing agent ratio
X['hardener_proportion'] = X['hardener'] / (X['hardener'] + X['wax'])
# 10. Blade pressure to viscosity ratio: blade_pressure / viscosity – mechanical force relative to ink flow
X['blade_pressure_to_viscosity'] = X['blade_pressure'] / X['viscosity']

# --- Preprocessing pipelines ---
# Separate original columns from derived ones for proper handling
original_cols = X.columns.tolist()

# Define categorical columns for encoding (original low‑cardinality + derived binary)
categorical_cols = []
low_card_categories = ['grain_screened', 'ink_color', 'proof_on_ctd_ink', 'blade_mfg',
                      'cylinder_division', 'paper_type', 'ink_type', 'direct_steam',
                      'solvent_type', 'type_on_cylinder', 'press_type', 'cylinder_size',
                      'paper_mill_location']
for col in low_card_categories:
    if col in X.columns:
        X[col] = X[col].astype(str)
        categorical_cols.append(col)

# Derived binary/categorical features (if any) can be added here as needed
binary_derived = ['direct_steam_indicator']
for col in binary_derived:
    if col in X.columns:
        X[col] = X[col].astype(int)
        categorical_cols.append(col)

# Numeric columns (all remaining)
numeric_cols = [c for c in X.columns if c not in categorical_cols]

# Imputation for numeric columns using median (robust to outliers)
num_imputer = SimpleImputer(strategy='median')
X[numeric_cols] = num_imputer.fit_transform(X[numeric_cols])

# Imputation for categorical columns using most frequent after grouping low‑frequency levels
# Simple mode imputation for low‑cardinality categories
cat_imputer = SimpleImputer(strategy='most_frequent')
X[categorical_cols] = cat_imputer.fit_transform(X[categorical_cols])

# Encoding categorical variables:
# - Target encoding for high‑cardinality (e.g., grain_screened, ink_color, blade_mfg, solvent_type, paper_mill_location, cylinder_size)
# - One‑hot encoding for low‑cardinality (already low, but keep as numeric after mode imputation)
# For simplicity, we apply LabelEncoder to all categoricals (since they are low‑cardinality after dropping high‑cardinality identifiers)
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    label_encoders[col] = le

# Scale numeric features using RobustScaler (median/IQR)
scaler = RobustScaler()
X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

# Final column ordering (optional)
X = X[numeric_cols + categorical_cols]

# === FEATURE_ENGINEERING_END ===
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is part of the pipeline, not a standalone step.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
# Algorithm recommendation: LogisticRegression is chosen as baseline with linear performance and probability estimates.
from sklearn.linear_model import LogisticRegression
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# === HYPERPARAMETERS_START ===
# Build the preprocessor: numeric -> SimpleImputer -> RobustScaler, categorical -> OneHotEncoder
numeric_features = numeric_cols
categorical_features = categorical_cols
preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', RobustScaler())
        ]), numeric_features),
        ('cat', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', pd.get_dummies)  # Simple one-hot encoding
        ]), categorical_features)
    ],
    remainder='drop'
)

model = ImbPipeline([
    ('preprocessor', preprocessor),
    ('sampler', SMOTE(random_state=RANDOM_SEED)),
    ('classifier', LogisticRegression(max_iter=1000, random_state=RANDOM_SEED))
])
# === HYPERPARAMETERS_END ===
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
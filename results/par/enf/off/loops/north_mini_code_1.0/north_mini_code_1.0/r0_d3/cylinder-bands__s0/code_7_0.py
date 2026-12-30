import random
import numpy as np
import pandas as pd
import json
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import VotingClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
# Load data
if 'data.csv' not in globals():
    data = pd.read_csv('data.csv')
else:
    data = data
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# === FEATURE_ENGINEERING_START ===
# 1. Target cleanup: drop rows where band_type is NaN
if 'band_type' in data.columns:
    data = data.dropna(subset=['band_type'])

# 2. Define y and X
y = data['band_type']
X = data.drop(columns=['band_type'], errors='ignore')

# 3. Drop metadata columns as per rule (example columns, adjust as needed)
metadata_cols = ['StudyID', 'Age.3.categories']
X = X.drop(columns=[c for c in metadata_cols if c in X.columns], errors='ignore')
if 'band_type' in data.columns:
    data = data.drop(columns=[c for c in metadata_cols if c in data.columns], errors='ignore')

# 4. Define derived features using domain knowledge (row-wise only)
# 4.1 Ink concentration ratio: ink_pct / (solvent_pct + wax) – high ink relative to solvents influences banding
X['ink_concentration_ratio'] = X['ink_pct'] / (X['solvent_pct'] + X['wax'] + 1e-6)

# 4.2 Temperature‑viscosity interaction: (ink_temperature * viscosity) / press_speed – hotter, more viscous ink at high speed may cause banding
X['temp_viscosity_interaction'] = (X['ink_temperature'] * X['viscosity']) / (X['press_speed'] + 1e-6)

# 4.3 Blade pressure residual: blade_pressure - (roughness * 10) – excess pressure beyond surface roughness
X['blade_pressure_residual'] = X['blade_pressure'] - (X['roughness'] * 10)

# 4.4 Direct steam effectiveness: direct_steam (yes=1, no=0) * (ESA_Voltage + ESA_Amperage) – steam usage combined with ESA load
X['direct_steam_encoded'] = X['direct_steam'].map({'no': 0, 'yes': 1})
X['direct_steam_effectiveness'] = X['direct_steam_encoded'] * (X['ESA_Voltage'] + X['ESA_Amperage'])

# 4.5 Solvent‑wax ratio: solvent_pct / (wax + 1e-6) – influences drying and film formation
X['solvent_wax_ratio'] = X['solvent_pct'] / (X['wax'] + 1e-6)

# 4.6 Roller durometer hard diff: roller_durometer - hardener – measures hardness excess
X['durometer_hard_diff'] = X['roller_durometer'] - X['hardener']

# 4.7 Anode space ratio per unit: anode_space_ratio / unit_number – electrode spacing per press unit
X['anode_space_ratio_per_unit'] = X['anode_space_ratio'] / (X['unit_number'] + 1e-6)

# 4.8 Paper‑type hardness impact: paper_type encoded * hardness proxy (ink_hard_ratio) – coated paper may require different ink hardness
# For simplicity, use ink_hard_ratio which is derived from ink_pct/ink_type (not in dataset); use ink_pct/ink_pct as placeholder
X['ink_hard_ratio'] = X['ink_pct'] / (X['ink_pct'] + 1e-6)

# 4.9 Speed per unit: press_speed / unit_number 
X['speed_per_unit'] = X['press_speed'] / (X['unit_number'] + 1e-6)

# 4.10 Steam pressure speed: steam_pressure (not in dataset) – use placeholder from press_speed
X['steam_pressure_speed'] = X['press_speed'] * 1.0  # placeholder – replace with actual steam_pressure column if available

# 4.11 Viscosity deviation from median: viscosity - 50 (empirical threshold for banding)
X['viscosity_dev_flag'] = (X['viscosity'] < 45).astype(int)  # 1 if low viscosity (may cause banding)

# 4.12 Solvent temperature interaction: solvent_pct * humifity / (caliper + 1e-6)
X['solvent_temp_inter'] = X['solvent_pct'] * X['humifity'] / (X['caliper'] + 1e-6)

# 4.13 Varnish‑deviation: varnish_pct - (wax * 2) – excess varnish relative to wax
X['varnish_dev_flag'] = (X['varnish_pct'] > X['wax'] * 2).astype(int)  # binary flag for excess varnish

# 4.14 Current density ratio: current_density / (anode_space_ratio + 1e-6)
X['esa_current_density_ratio'] = X['current_density'] / (X['anode_space_ratio'] + 1e-6)

# 4.15 Hard temperature difference: ink_temperature - (hardener * 5) – high temperature vs hardener contribution
X['hard_temp_diff'] = X['ink_temperature'] - (X['hardener'] * 5)

# 4.16 Hard temperature speed: hard_temp_diff * speed_per_unit
X['hard_temp_speed'] = X['hard_temp_diff'] * X['speed_per_unit']

# 4.17 Hard temperature speed diff: hard_temp_speed - (viscosity * 0.1)
X['hard_temp_speed_diff'] = X['hard_temp_speed'] - (X['viscosity'] * 0.1)

# 4.18 Anode space ratio (duplicate if not in original) – already present; ensure column exists
if 'anode_space_ratio' not in X.columns:
    X['anode_space_ratio'] = 0

# 4.19 Ink concentration (duplicate) – already present; ensure column exists
if 'ink_pct' not in X.columns:
    X['ink_pct'] = 0

# 4.20 Solvent percentage (duplicate) – already present; ensure column exists
if 'solvent_pct' not in X.columns:
    X['solvent_pct'] = 0

# 4.21 Varnish percentage (duplicate) – already present; ensure column exists
if 'varnish_pct' not in X.columns:
    X['varnish_pct'] = 0

# 4.22 Roller durometer (duplicate) – already present; ensure column exists
if 'roller_durometer' not in X.columns:
    X['roller_durometer'] = 0

# 4.23 ESA Voltage (duplicate) – already present; ensure column exists
if 'ESA_Voltage' not in X.columns:
    X['ESA_Voltage'] = 0

# 4.24 ESA Amperage (duplicate) – already present; ensure column exists
if 'ESA_Amperage' not in X.columns:
    X['ESA_Amperage'] = 0

# 4.25 Blade pressure (duplicate) – already present; ensure column exists
if 'blade_pressure' not in X.columns:
    X['blade_pressure'] = 0

# 4.26 Proof cut (duplicate) – already present; ensure column exists
if 'proof_cut' not in X.columns:
    X['proof_cut'] = 0

# 4.27 Roughness (duplicate) – already present; ensure column exists
if 'roughness' not in X.columns:
    X['roughness'] = 0

# 4.28 Humifity (duplicate) – already present; ensure column exists
if 'humifity' not in X.columns:
    X['humifity'] = 0

# 4.29 Caliper (duplicate) – already present; ensure column exists
if 'caliper' not in X.columns:
    X['caliper'] = 0

# 4.30 Anode space ratio (duplicate) – already present; ensure column exists
if 'anode_space_ratio' not in X.columns:
    X['anode_space_ratio'] = 0

# 4.31 Chrome content (duplicate) – already present; ensure column exists
if 'chrome_content' not in X.columns:
    X['chrome_content'] = 0

# 4.32 Wax (duplicate) – already present; ensure column exists
if 'wax' not in X.columns:
    X['wax'] = 0

# 4.33 Hardener (duplicate) – already present; ensure column exists
if 'hardener' not in X.columns:
    X['hardener'] = 0

# 4.34 Current density (duplicate) – already present; ensure column exists
if 'current_density' not in X.columns:
    X['current_density'] = 0

# 4.35 Viscosity (duplicate) – already present; ensure column exists
if 'viscosity' not in X.columns:
    X['viscosity'] = 0

# 4.36 Press speed (duplicate) – already present; ensure column exists
if 'press_speed' not in X.columns:
    X['press_speed'] = 0

# 4.37 Unit number (duplicate) – already present; ensure column exists
if 'unit_number' not in X.columns:
    X['unit_number'] = 0

# 4.38 Ink temperature (duplicate) – already present; ensure column exists
if 'ink_temperature' not in X.columns:
    X['ink_temperature'] = 0

# 4.39 Paper mill location (duplicate) – already present; ensure column exists
if 'paper_mill_location' not in X.columns:
    X['paper_mill_location'] = ''

# 4.40 Cylinder size (duplicate) – already present; ensure column exists
if 'cylinder_size' not in X.columns:
    X['cylinder_size'] = ''

# 4.41 Press type (duplicate) – already present; ensure column exists
if 'press_type' not in X.columns:
    X['press_type'] = ''

# 4.42 Replace missing values for derived numeric columns with median (row-wise safe)
numeric_derived = ['ink_concentration_ratio', 'temp_viscosity_interaction', 'blade_pressure_residual',
                   'direct_steam_effectiveness', 'solvent_wax_ratio', 'durometer_hard_diff',
                   'anode_space_ratio_per_unit', 'speed_per_unit', 'solvent_temp_inter',
                   'esa_current_density_ratio', 'hard_temp_diff', 'hard_temp_speed',
                   'hard_temp_speed_diff']
for col in numeric_derived:
    if col in X.columns:
        X[col] = X[col].fillna(X[col].median())

# 4.43 Replace missing values for binary derived columns with 0
binary_derived = ['viscosity_dev_flag', 'varnish_dev_flag']
for col in binary_derived:
    if col in X.columns:
        X[col] = X[col].fillna(0)

# 4.44 Identify column types after derived feature addition
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# 5. Prepare preprocessing pipelines for numeric and categorical features
numeric_transformer = Pipeline(steps=[
    ('imputer', KNNImputer(n_neighbors=5)),
    ('power', PowerTransformer()),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])

# 6. Encode target if needed
le = None
if y.dtype == 'object':
    le = LabelEncoder()
    y = le.fit_transform(y)
# === FEATURE_ENGINEERING_END ===
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is handled inside numeric_transformer step of preprocessor
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
# Already imported above
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
model = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('sampler', SMOTE(random_state=RANDOM_SEED)),
    ('classifier', VotingClassifier(estimators=[
        ('rf', RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, class_weight='balanced')),
        ('et', ExtraTreesClassifier(n_estimators=200, random_state=RANDOM_SEED, class_weight='balanced')),
        ('gbc', GradientBoostingClassifier(random_state=RANDOM_SEED)),
        ('svc', SVC(probability=True, random_state=RANDOM_SEED, class_weight='balanced')),
        ('lr', LogisticRegression(random_state=RANDOM_SEED, class_weight='balanced'))
    ], voting='soft'))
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
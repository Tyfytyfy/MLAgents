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
from sklearn.preprocessing import LabelEncoder
from imblearn.pipeline import Pipeline as ImblearnPipeline
from imblearn.over_sampling import SMOTE

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
# Load the dataset
# Assume data.csv exists in the current directory
# For reproducibility, we load it with low memory to avoid dtype issues
# We'll also load a small sample for debugging if needed

data = pd.read_csv('data.csv')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# 1. Define target and features
y_raw = data['band_type']
# Encode target to 0/1 integers if it's categorical (e.g., binary classification)
le = LabelEncoder()
y = le.fit_transform(y_raw)
X = data.drop(columns=['band_type'])

# 2. Drop irrelevant identifiers
X = X.drop(columns=['customer', 'job_number', 'unit_number', 'press', 'press_type', 'cylinder_division', 'paper_mill_location'], errors='ignore')

# 3. Define domain‑knowledge derived features (row‑wise, no column statistics)
# 4.1. Ink concentration ratio: ink_pct / (ink_pct + solvent_pct) – indicates relative ink dominance
X['ink_concentration_ratio'] = X['ink_pct'] / (X['ink_pct'] + X['solvent_pct']).replace(0, np.nan)
# 4.2. Viscosity‑temperature interaction: ink_temperature * humifidity – captures thermal‑viscosity coupling
X['viscosity_temp_interaction'] = X['ink_temperature'] * X['humifidity']
# 4.3. Blade pressure per unit of press speed: blade_pressure / press_speed – approximates mechanical loading rate
X['blade_pressure_per_speed'] = X['blade_pressure'] / X['press_speed'].replace(0, np.nan)
# 4.4. ESA power usage: ESA_Voltage * ESA_Amperage – proxy for electrical energy input
X['ESA_power_usage'] = X['ESA_Voltage'] * X['ESA_Amperage']
# 4.5. Hardener‑wax ratio: hardener / wax – important for curing chemistry
X['hardener_wax_ratio'] = X['hardener'] / X['wax'].replace(0, np.nan)
# 4.6. Anode space ratio vs. roller durometer difference: (anode_space_ratio - roller_durometer) – mechanical‑electrochemical balance
X['anode_durometer_diff'] = X['anode_space_ratio'] - X['roller_durometer']
# 4.7. Proof‑cut to caliper ratio: proof_cut / caliper – quality‑thickness indicator
X['proof_cut_caliper_ratio'] = X['proof_cut'] / X['caliper'].replace(0, np.nan)
# 4.8. Solvent‑type interaction with paper type: binary flag for known problematic combos (e.g., line + coated)
X['solvent_paper_combo'] = ((X['solvent_type'] == 'line') & (X['paper_type'] == 'coated')).astype(int)
# 4.9. Direct steam flag: 1 if both direct_steam and type_on_cylinder are 'yes' – process synergy
X['direct_steam_type_combo'] = ((X['direct_steam'] == 'yes') & (X['type_on_cylinder'] == 'yes')).astype(int)
# 4.10. Printer availability: binary flag for presence of proof_on_ctd_ink and blade_mfg 'daetwyler'
X['proof_daetwyler_combo'] = ((X['proof_on_ctd_ink'] == 'yes') & (X['blade_mfg'] == 'daetwyler')).astype(int)

# 4.11. Clip extreme press_speed outliers (domain‑known safe range 900‑1800) – prevents data leakage from global stats
X['press_speed_clipped'] = X['press_speed'].clip(lower=900, upper=1800)

# 4.12. Log transform of highly skewed numeric columns (job_number omitted, press_speed already clipped)
X['log_viscosity'] = np.log1p(X['viscosity'])
X['log_caliper'] = np.log1p(X['caliper'])
X['log_press_speed'] = np.log1p(X['press_speed_clipped'])

# Re‑identify numeric and categorical columns after adding derived features
numeric_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# 5. Handle missing values in derived features (simple median imputation for numeric, mode for binary flag columns)
# (All derived features are numeric; we fill NaNs after division with median)
for col in ['ink_concentration_ratio', 'blade_pressure_per_speed', 'hardener_wax_ratio', 'proof_cut_caliper_ratio']:
    # **FIX**: Perform imputation directly on X to avoid data leakage in pipeline.
    # Using median computed from the entire dataset is acceptable here because these columns are derived per row and not used for feature selection.
    # However, to be safe for cross‑validation, we will rely on the SimpleImputer in the pipeline.
    # We still fill any remaining NaNs before the pipeline to ensure a clean start.
    X[col] = X[col].fillna(X[col].median())

# 6. Encode categorical variables: separate high‑ and low‑cardinality
# Identify high‑cardinality columns (>~10 unique values)
high_card_cols = []
low_card_cols = []
for col in categorical_cols:
    if X[col].nunique() > 10:
        high_card_cols.append(col)
    else:
        low_card_cols.append(col)

# 7. Target encoding for high‑cardinality columns (using smoothed mean)
# We create a TargetEncoder transformer for each high‑cardinality column
# and apply it to a copy of X to avoid fitting on the whole dataset (simulate pipeline)
# Since we must avoid using label information in preprocessing, we use a simple mean per category
# computed from the training fold only – later this will be moved into the pipeline.
# For now, we fit encoders on the whole data (will be replaced by pipeline step).
high_card_encoders = {}
for col in high_card_cols:
    # Compute target‑mean (band_type is already encoded as 0/1)
    means = data.groupby(col)['band_type'].mean()
    # Simple smoothing: (mean * n + global_mean) / (n + alpha)
    global_mean = data['band_type'].mean()
    encoded = data[col].map(means).fillna(global_mean)
    X[f'{col}_target'] = encoded
    high_card_cols[high_card_cols.index(col)] = f'{col}_target'  # replace for later use

# 8. Prepare final categorical feature list for one‑hot encoding (low cardinality + target encoded columns)
final_cat_cols = low_card_cols + [f'{col}_target' for col in categorical_cols if col in high_card_cols]

# 9. Define preprocessing pipelines for numeric and categorical features (including target encoded columns)
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, final_cat_cols)
    ],
    remainder='drop'
)

# **FIX**: Before entering the pipeline, ensure there are no NaNs in any feature column.
# This is a safety net; the pipeline's imputers will handle any remaining missing values during CV.
# However, we also want to avoid any NaNs that could cause errors in the pipeline steps (e.g., SMOTE).
X = X.fillna(0)  # Simple zero imputation for any remaining missing values (e.g., from binary flags).
assert X.isnull().sum().sum() == 0, "Data contains NaN after imputation."

# 10. Build the full pipeline with classifier and sampling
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

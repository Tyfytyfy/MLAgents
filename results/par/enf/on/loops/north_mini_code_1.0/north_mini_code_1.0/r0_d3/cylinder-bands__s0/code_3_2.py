import random
import numpy as np
import pandas as pd
import json
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === IMPORTS_START ===
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis as QDA
import warnings
warnings.filterwarnings('ignore')
# === IMPORTS_END ===

# === DATA_LOADING_START ===
# Load data, ensure it exists and is readable
try:
    data = pd.read_csv('data.csv')
except Exception as e:
    raise RuntimeError(f"Failed to load data.csv: {e}")

# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis as QDA
import warnings
warnings.filterwarnings('ignore')

# === FEATURE_ENGINEERING_START ===

# 1. Target cleanup: drop rows where band_type is NaN
if 'band_type' in data.columns:
    data = data.dropna(subset=['band_type'])
else:
    raise ValueError("Target column 'band_type' not found in dataset")

# 2. Define y and X
y = data['band_type']
X = data.drop(columns=['band_type'], errors='ignore')

# 3. Drop columns as per requirement list
cols_to_drop = ['customer', 'job_number', 'grain_screened', 'ink_color', 'proof_on_ctd_ink',
                'blade_mfg', 'cylinder_division', 'paper_type', 'ink_type', 'direct_steam',
                'solvent_type', 'type_on_cylinder', 'press_type', 'press', 'unit_number',
                'cylinder_size', 'paper_mill_location', 'band_type']
X = X.drop(columns=cols_to_drop, errors='ignore')

# 4. Define derived features based on domain knowledge (row-wise only)
# a) Ink concentration index: ratio of ink_pct to solvent_pct, capped to avoid extremes
X['ink_conc_idx'] = X['ink_pct'].clip(lower=0) / X['solvent_pct']
X['ink_conc_idx'] = X['ink_conc_idx'].fillna(1.0)

# b) Process efficiency: press_speed / varnish_pct, if varnish_pct > 0 else large constant
X['proc_eff'] = np.where(X['varnish_pct'] > 0, X['press_speed'] / X['varnish_pct'], 1e6)

# c) Ink temperature deviation from ideal range (15-18) as absolute difference
X['ink_temp_dev'] = (X['ink_temperature'] - 15).abs()

# d) Hardness ratio: hardener / (wax + 0.01) to avoid division by zero
X['hardness_ratio'] = X['hardener'] / (X['wax'] + 0.01)

# e) Anode utilization: chrome_content / anode_space_ratio (economic efficiency of chrome usage)
X['anode_util'] = X['chrome_content'] / X['anode_space_ratio'].replace(0, np.nan)
X['anode_util'] = X['anode_util'].fillna(X['chrome_content'].median())

# f) Blade pressure per unit area: blade_pressure / (press * 0.01) approximating pressure distribution
X['blade_pressure_density'] = X['blade_pressure'] / (X['press'] * 0.01)
X['blade_pressure_density'] = X['blade_pressure_density'].replace([np.inf, -np.inf], np.nan)
X['blade_pressure_density'] = X['blade_pressure_density'].fillna(X['blade_pressure'].median())

# g) Total solids content: (ink_pct + solvent_pct + varnish_pct) / 100
X['total_solids'] = (X['ink_pct'] + X['solvent_pct'] + X['varnish_pct']) / 100.0

# h) Viscosity deviation from median: absolute difference from median viscosity (robust central tendency)
median_viscosity = X['viscosity'].median()
X['viscosity_dev'] = (X['viscosity'] - median_viscosity).abs()

# i) Current density percentile rank across the dataset (row-wise percentile of current_density)
# Compute percentile rank using vectorized approach (no fitting on y)
X['current_density_pct'] = X['current_density'].rank(method='first') / len(X['current_density'])
X['current_density_pct'] = X['current_density_pct'].clip(0, 1)

# j) Binary feature: high roughness threshold (> 1.0) known to affect banding
X['high_roughness'] = (X['roughness'] > 1.0).astype(int)

# k) Ink type interaction with press type: one-hot encoded combined category (preserves low cardinality)
X['ink_press_combo'] = X['ink_type'].astype(str) + '_' + X['press_type'].astype(str)

# l) Categorical: paper_type == 'coated' (binary indicator)
X['paper_coated'] = (X['paper_type'] == 'coated').astype(int)

# m) Numeric: time factor based on timestamp (extract month from timestamp)
X['timestamp_month'] = pd.to_datetime(X['timestamp'], format='%Y%m%d', errors='coerce').dt.month
X['timestamp_month'] = X['timestamp_month'].fillna(X['timestamp_month'].median())

# n) Ratio of caliper to ink_temperature (thermal expansion effect)
X['caliper_temp_ratio'] = X['caliper'] / X['ink_temperature'].replace(0, np.nan)
X['caliper_temp_ratio'] = X['caliper_temp_ratio'].fillna(X['caliper'].median())

# o) ESA power consumption: ESA_Voltage * ESA_Amperage
X['esa_power'] = X['ESA_Voltage'] * X['ESA_Amperage']

# p) Efficiency of ink mixing: (ink_pct / (ink_pct + solvent_pct)). Clip to avoid division by zero
X['ink_mix_eff'] = X['ink_pct'] / (X['ink_pct'] + X['solvent_pct']).replace(0, np.nan)
X['ink_mix_eff'] = X['ink_mix_eff'].fillna(0.5)

# q) Binary feature: high blade pressure (> median) indicating potential damage
median_blade_pressure = X['blade_pressure'].median()
X['high_blade_pressure'] = (X['blade_pressure'] > median_blade_pressure).astype(int)

# r) Difference between ink temperature and ambient (humifidity) scaled: (ink_temperature - humifidity/100)
X['temp_humidity_diff'] = X['ink_temperature'] - (X['humifidity'] / 100.0)

# s) Log-scaled press speed to reduce skew for high values
X['log_press_speed'] = np.log1p(X['press_speed'])

# t) Interaction of hardener and wax (product) as a measure of curing agent synergy
X['hardener_wax_prod'] = X['hardener'] * X['wax']

# u) Binary feature: if any of the critical process variables exceed known problematic thresholds
X['critical_fail'] = ((X['roughness'] > 1.2) | (X['blade_pressure'] > 50) | (X['viscosity'] > 60)).astype(int)

# v) Ratio of ESA power to press_speed (energy efficiency per unit of line speed)
X['esa_power_efficiency'] = X['esa_power'] / (X['press_speed'].replace(0, np.nan))
X['esa_power_efficiency'] = X['esa_power_efficiency'].fillna(X['esa_power_efficiency'].median())

# w) Binary feature: high total solids (> 0.5) may indicate excessive coating
X['high_total_solids'] = (X['total_solids'] > 0.5).astype(int)

# x) Difference in chrome content relative to median (potential plating variation)
median_chrome = X['chrome_content'].median()
X['chrome_content_dev'] = X['chrome_content'] - median_chrome

# y) Binary feature: if ink_type is 'cover' (a specific formulation that can cause banding)
X['ink_type_cover'] = (X['ink_type'] == 'cover').astype(int)

# z) Ratio of hardener to wax (curing agent balance)
X['hardener_to_wax_ratio'] = X['hardener'] / (X['wax'] + 0.01)

# Re-define column types after derived features are added
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Prepare preprocessing pipelines for numeric and categorical features
numeric_transformer = Pipeline(steps=[
    ('imputer', KNNImputer(n_neighbors=5)),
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
from sklearn.ensemble import RandomForestClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Use ImbPipeline from imblearn for SMOTE integration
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

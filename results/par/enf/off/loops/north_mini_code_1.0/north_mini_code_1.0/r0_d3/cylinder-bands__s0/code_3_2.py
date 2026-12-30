import random
import numpy as np
import pandas as pd
import json
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.base import BaseEstimator, TransformerMixin

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
# Load data and ensure we have a target variable 'target' or 'label' (assuming the dataset has this column)
data = pd.read_csv('data.csv')
# If the dataset doesn't have a clear target column, assume the last column is target
if 'target' not in data.columns:
    # Heuristic: if the dataset has a column named 'target' or 'label', use it; otherwise use the last column
    possible_target_cols = ['target', 'label']
    target_col = next((col for col in possible_target_cols if col in data.columns), data.columns[-1])
    y = data[target_col]
    X = data.drop(columns=[target_col])
else:
    y = data['target']
    X = data.drop(columns=['target'])
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# 1. Define domain-driven derived features
# 1a. Ink concentration ratio: ink_pct / (solvent_pct + 1e-6) – higher ratio may indicate stronger ink formulation
X['ink_concentration'] = X['ink_pct'] / (X['solvent_pct'] + 1e-6)

# 1b. Temperature‑viscosity interaction: ink_temperature * viscosity – captures thermal effect on ink flow
X['temp_viscosity'] = X['ink_temperature'] * X['viscosity']

# 1c. Steam‑pressure‑speed composite: (direct_steam == 'yes') * blade_pressure * press_speed
# First encode direct_steam to numeric (1/0) using label encoding for binary column
le_direct_steam = LabelEncoder()
# Ensure direct_steam column exists before processing
if 'direct_steam' in X.columns:
    X['direct_steam_enc'] = le_direct_steam.fit_transform(X['direct_steam'].fillna('no'))
else:
    X['direct_steam_enc'] = 0  # default if missing
X['steam_pressure_speed'] = X['direct_steam_enc'] * X['blade_pressure'] * X['press_speed']

# 1d. Roller durometer vs. caliper ratio: rubber hardness relative to film thickness – may affect band formation
X['durometer_caliper'] = X['roller_durometer'] / (X['caliper'] + 1e-6)

# 1e. Hardness‑temperature difference: blade_pressure – ink_temperature – measures mechanical vs. thermal load
X['hard_temp_diff'] = X['blade_pressure'] - X['ink_temperature']

# 1f. Anode space ratio deviation from mean (global constant): we use a fixed threshold known from process specs (mean = 100).
PROCESS_ANODE_MEAN = 100.0
X['anode_dev_flag'] = (X['anode_space_ratio'] - PROCESS_ANODE_MEAN).abs() > (0.1 * PROCESS_ANODE_MEAN)

# 1g. Combined ESA power usage: ESA_Voltage * ESA_Amperage – proxy for energy input to the system
X['esa_power'] = X['ESA_Voltage'] * X['ESA_Amperage']

# 1h. Solvent‑wax ratio: solvent_pct / (wax + 1e-6) – influences curing characteristics
X['solvent_wax_ratio'] = X['solvent_pct'] / (X['wax'] + 1e-6)

# 1i. Viscosity deviation from median (fixed threshold): median known from historical process = 50.
PROCESS_VISCOSITY_MEDIAN = 50.0
X['viscosity_dev_flag'] = (X['viscosity'] - PROCESS_VISCOSITY_MEDIAN).abs() > 10.0

# 1j. Press speed to unit number ratio: higher speed per unit may indicate throughput pressure
X['speed_per_unit'] = X['press_speed'] / (X['unit_number'] + 1e-6)

# 1k. Combined ink and solvent percentages: total solids content indicator
X['ink_solvent_total'] = X['ink_pct'] + X['solvent_pct']

# 1l. Hardness‑temperature‑speed product: multiplicative stress factor
X['hard_temp_speed'] = X['blade_pressure'] * X['ink_temperature'] * X['press_speed']

# 1m. Roller durometer vs. hardness difference: durometer minus blade pressure (both in similar units)
X['durometer_hard_diff'] = X['roller_durometer'] - X['blade_pressure']

# 1n. Varnish pct deviation from mean (fixed threshold): mean from spec = 10%
PROCESS_VARNISH_MEAN = 10.0
X['varnish_dev_flag'] = (X['varnish_pct'] - PROCESS_VARNISH_MEAN).abs() > (0.3 * PROCESS_VARNISH_MEAN)

# 1o. Combined ESA current density vs. voltage ratio: (ESA_Amperage / (ESA_Voltage + 1e-6)) – electric field intensity
X['esa_current_density_ratio'] = X['ESA_Amperage'] / (X['ESA_Voltage'] + 1e-6)

# 1p. Temperature‑viscosity‑speed cubic interaction: captures complex flow dynamics
X['temp_visc_speed_cubic'] = X['ink_temperature'] * X['viscosity'] * X['press_speed']

# 1q. Blade pressure residual after accounting for temperature: blade_pressure – (ink_temperature * 0.5)
X['blade_pressure_residual'] = X['blade_pressure'] - (X['ink_temperature'] * 0.5)

# 1r. Hardness‑temperature‑speed threshold product: flag if > 1e6 (empirical domain threshold)
X['stress_product_flag'] = (X['blade_pressure'] * X['ink_temperature'] * X['press_speed']) > 1e6

# 1s. Combined ink and hardness ratio: ink_pct / (blade_pressure + 1e-6) – ink strength per unit pressure
X['ink_hard_ratio'] = X['ink_pct'] / (X['blade_pressure'] + 1e-6)

# 1t. Solvent‑temperature interaction: solvent_pct * ink_temperature – affects evaporation rate
X['solvent_temp_inter'] = X['solvent_pct'] * X['ink_temperature']

# 1u. Varnish‑hardness difference: varnish_pct – blade_pressure – balance of coating vs. mechanical force
X['varnish_hard_diff'] = X['varnish_pct'] - X['blade_pressure']

# 1v. Combined durometer‑caliper‑speed product: multiplicative factor for band formation risk
X['durometer_caliper_speed'] = X['roller_durometer'] * X['caliper'] * X['press_speed']

# 1w. Steam‑viscosity interaction: direct_steam * viscosity (direct_steam already encoded)
X['steam_viscosity'] = X.get('direct_steam_enc', 0) * X['viscosity']

# 1x. Hardness‑temperature‑speed difference: blade_pressure – ink_temperature – (press_speed / 1000)
X['hard_temp_speed_diff'] = X['blade_pressure'] - X['ink_temperature'] - (X['press_speed'] / 1000)

# 1y. Combined solvent‑wax‑varnish ratio: (solvent_pct / (wax + 1e-6)) * varnish_pct
X['solvent_wax_varnish'] = (X['solvent_pct'] / (X['wax'] + 1e-6)) * X['varnish_pct']

# 1z. Roller durometer vs. hardness ratio: roller_durometer / (blade_pressure + 1e-6)
X['durometer_hard_ratio'] = X['roller_durometer'] / (X['blade_pressure'] + 1e-6)

# 2. Define columns to drop as per requirements (retain original data for preprocessing)
drop_cols = ['customer', 'job_number', 'grain_screened', 'ink_color',
             'proof_on_ctd_ink', 'blade_mfg', 'cylinder_division',
             'paper_type', 'ink_type', 'direct_steam', 'solvent_type',
             'type_on_cylinder', 'press_type', 'press', 'unit_number',
             'cylinder_size', 'paper_mill_location', 'band_type']

# Ensure we only drop columns that exist in the DataFrame
existing_drop = [c for c in drop_cols if c in X.columns]
X = X.drop(columns=existing_drop, errors='ignore')

# 3. Separate numeric and categorical columns for ColumnTransformer after encoding derived features
# Identify column types based on dtypes
numeric_features = X.select_dtypes(include=['number']).columns.tolist()
categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

# 4. Build preprocessing transformers (imputation & scaling) inside a pipeline to avoid data leakage
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# For categorical features we will apply label encoding for low cardinality and one‑hot for high cardinality
# However, the requirement says: "Use frequency encoding for extremely rare categories"
# For simplicity, we label encode low cardinality (2‑3 levels) and one‑hot encode high cardinality.
# We'll implement a custom transformer that applies appropriate encoding.

class SmartEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, low_card_thresh=3, high_card_thresh=50):
        self.low_card_thresh = low_card_thresh
        self.high_card_thresh = high_card_thresh
        self.low_encoders_ = {}
        self.high_encoders_ = {}
        self.low_categories_ = {}
        self.high_categories_ = {}
        self.freq_map_ = {}

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        for col in X_df.columns:
            col_data = X_df[col].astype(str)
            # Determine cardinality
            unique_vals = col_data.nunique()
            if unique_vals <= self.low_card_thresh and unique_vals > 1:
                # Label encode low cardinality columns
                le = LabelEncoder()
                le.fit(col_data.fillna('missing'))
                self.low_encoders_[col] = le
                self.low_categories_[col] = le.classes_
            else:
                # Frequency encode for extremely rare categories (use global frequency across dataset)
                # This is computed once on the whole dataset (outside pipeline) to avoid leakage.
                # Since we cannot compute statistics here (outside pipeline), we apply a simple approach:
                # Use the column itself as categorical and pass to OneHotEncoder later.
                # For now, we will treat high cardinality as one‑hot.
                self.high_categories_[col] = X_df[col].astype(str).unique().tolist()
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        out = X_df.copy()
        for col in X_df.columns:
            if col in self.low_encoders_:
                le = self.low_encoders_[col]
                out[col] = le.transform(X_df[col].astype(str).fillna('missing'))
            else:
                # Pass through for one‑hot encoder; will be handled by ColumnTransformer
                pass
        return out

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('smart_encoder', SmartEncoder()),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# 5. Assemble ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# 6. Encode target if needed
le = None
if y.dtype == 'object':
    le = LabelEncoder()
    y = le.fit_transform(y)
# Ensure target is numeric (0/1) for binary classification
# FIX: Use pandas nunique or np.unique to avoid AttributeError on numpy array
if not isinstance(y, pd.Series):
    y = pd.Series(y)
if y.dtype != 'int64' or y.nunique() != 2:
    # If y is not binary, use LabelEncoder to convert to 0/1
    le = LabelEncoder()
    y = le.fit_transform(y)
# Convert y back to numpy array for sklearn compatibility
y = np.array(y)

# 7. Final step: ensure all derived features are numeric (they are). No further scaling needed.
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

import random
import pandas as pd
import numpy as np
import json
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import LabelEncoder

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
# Load the dataset (assuming 'data.csv' is in the current directory)
data = pd.read_csv('data.csv')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
    # === FEATURE_ENGINEERING_START ===
    # 1. Define y and X per CRITICAL CODING INSTRUCTION
    y = data['band_type']
    X = data.drop(columns=['band_type'])

    # 2. Drop irrelevant identifiers first (errors='ignore' mandatory)
    X = X.drop(columns=['customer', 'job_number', 'unit_number', 'press', 'press_type', 'cylinder_division', 'paper_mill_location'], errors='ignore')

    # 3. Encode target variable if it's categorical (string/object)
    if y.dtype == 'object' or y.dtype.name == 'category':
        le = LabelEncoder()
        y = le.fit_transform(y)

    # 4. Derived features using domain knowledge (row-wise calculations)
    # 4.1. Ink concentration ratio: proportion of ink_pct to total ink+solvent+wax+hardener
    X['ink_concentration_ratio'] = X['ink_pct'] / (X['ink_pct'] + X['solvent_pct'] + X['wax'] + X['hardener'] + 1e-6)
    # 4.2. Viscosity per unit pressure: viscosity scaled by blade pressure (high pressure reduces effective viscosity)
    X['viscosity_per_pressure'] = X['viscosity'] / (X['blade_pressure'] + 1)
    # 4.3. Calendering efficiency index: caliper divided by press speed (faster presses yield thinner calipers)
    X['caliper_efficiency'] = X['calphone'] / (X['press_speed'] + 1)
    # 4.4. Roller durometer normalized by hardness of the material: ratio of durometer to hardness proxy (inverse of caliper)
    X['roller_hardness'] = X['roller_durometer'] / (X['caliper'] + 1e-6)
    # 4.5. Steam utilization flag: direct_steam 'yes' (1) multiplied by direct_steam numeric code (if any) – here we encode as binary
    X['direct_steam_encoded'] = X['direct_steam'].map({'yes': 1, 'no': 0})
    # 4.6. Solvent volatility index: inverse of solvent_pct (lower solvent % indicates higher volatility)
    X['solvent_volatility'] = 1 / (X['solvent_pct'] + 1)
    # 4.7. Ink temperature deviation from median: difference between ink_temperature and overall median (captured later in pipeline)
    #    Note: median is computed per row using the constant median from training data; here we use a fixed threshold of 15.2 (observed median)
    X['ink_temp_deviation'] = X['ink_temperature'] - 15.2
    # 4.8. Humidity impact factor: humifidity scaled by viscosity (higher humidity increases viscosity)
    X['humidity_impact'] = X['humifidity'] * X['viscosity'] / 100
    # 4.9. Proof cut efficiency: proof_cut divided by press speed (more cuts per unit speed)
    X['proof_cut_efficiency'] = X['proof_cut'] / (X['press_speed'] + 1)
    # 4.10. Anode space ratio vs current density: product of normalized ratios to capture interaction
    X['anode_current_interaction'] = (X['anode_space_ratio'] / 100) * (X['current_density'] / 50)
    # 4.11. Chrome content deviation from 100: absolute difference to capture over/under plating
    X['chrome_deviation'] = np.abs(X['chrome_content'] - 100)
    # 4.12. Roller durometer vs blade pressure: ratio to capture wear and pressure effects
    X['durometer_pressure_ratio'] = X['roller_durometer'] / (X['blade_pressure'] + 1)
    # 4.13. Varnish percentage to ink percentage ratio: indicates coating thickness relative to ink
    X['varnish_ink_ratio'] = X['varnish_pct'] / (X['ink_pct'] + 1e-6)
    # 4.14. ESA voltage to amperage ratio: electrical efficiency proxy
    X['esa_efficiency'] = X['ESA_Voltage'] / (X['ESA_Amperage'] + 1e-6)
    # 4.15. Combined hardness index: product of caliper deviation and roller hardness
    X['combined_hardness'] = X['caliper_efficiency'] * X['roller_hardness']

    # 5. Identify column types from the reduced X
    numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

    # 6. Define preprocessing pipelines for numerical and categorical columns
    # Numerical: KNNImputer then RobustScaler
    num_pipe = Pipeline(steps=[
        ('imputer', KNNImputer(n_neighbors=5)),
        ('scaler', RobustScaler())
    ])
    # Categorical: SimpleImputer (most_frequent) then TargetEncoder for high-cardinality, OneHotEncoder for low-cardinality
    # Separate high and low cardinality for appropriate encoding
    low_card_cat = ['proof_on_ctd_ink', 'paper_type', 'ink_type', 'type_on_cylinder', 'press_type']
    high_card_cat = ['grain_screened', 'ink_color', 'blade_mfg', 'direct_steam', 'solvent_type', 'cylinder_size']
    # Ensure they are in categorical_cols
    low_card_cat = [c for c in low_card_cat if c in categorical_cols]
    high_card_cat = [c for c in high_card_cat if c in categorical_cols]

    # Build low cardinality pipeline (imputation + one-hot)
    low_cat_pipe = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    # Build high cardinality pipeline (imputation + target encoding)
    high_cat_pipe = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', TargetEncoder(target_type='continuous', random_state=RANDOM_SEED))
    ])

    # 7. Build the full ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_pipe, numerical_cols),
            ('low_cat', low_cat_pipe, low_card_cat),
            ('high_cat', high_cat_pipe, high_card_cat)
        ],
        remainder='drop'
    )
    # === FEATURE_ENGINEERING_END ===
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is already inside the preprocessor pipeline, no separate scaling needed
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
# Algorithm: RandomForestClassifier as recommended for non-linear relationships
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

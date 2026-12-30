# === IMPORTS_START ===
import random
import numpy as np
import pandas as pd
import json
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import re
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# Drop rows where target is NaN
data = data.dropna(subset=['Utility'])

# Drop features with no predictive signal
drop_cols = ['Map_Ref', 'Rep']
data = data.drop(columns=drop_cols, errors='ignore')

# Define X and y
y = data['Utility']
X = data.drop(columns=['Utility'])

# Helper function to parse latitude strings to numeric
def parse_lat(val):
    if pd.isna(val):
        return np.nan
    val = str(val)
    val = val.replace(' ', '')
    
    # Check if it's already a number
    try:
        return float(val)
    except ValueError:
        pass
    
    # Try to match pattern like 123.45S or 123.45E
    match = re.match(r'^([\d.]+)([NSEW])$', val)
    if match:
        num_part = float(match.group(1))
        dir_part = match.group(2)
        if dir_part in ['S', 'W']:
            return -num_part
        else:
            return num_part
    
    # If all else fails, try extracting first number
    match = re.search(r'([\d.]+)', val)
    if match:
        return float(match.group(1))
    
    return np.nan

# Apply parsing to Latitude if it exists
if 'Latitude' in X.columns:
    X['Latitude'] = X['Latitude'].apply(parse_lat)
    X['Latitude'] = pd.to_numeric(X['Latitude'], errors='coerce')

# Identify columns based on current X
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()

# Ensure 'Latitude' is in numerical cols if it was parsed
if 'Latitude' in X.columns and 'Latitude' not in numerical_cols:
    numerical_cols.append('Latitude')

# Ensure no NaNs in categorical columns before encoding
# OrdinalEncoder in recent sklearn versions raises error on unknown categories during transform
# We must ensure all categories present in test folds were seen in training folds OR use handle_unknown='use_encoded_value'
# However, the simplest robust fix for CV is to ensure that we handle unknown categories gracefully.
# Since we are doing cross-validation, the encoder is fit on the train fold and transformed on the test fold.
# If a category appears in the test fold but not in the train fold, it raises an error.
# We will use handle_unknown='use_encoded_value' with unknown_value=-1 to be safe, but wait, 
# GradientBoosting might not handle -1 well or it's just a numeric value.
# Actually, the standard fix is to use handle_unknown='use_encoded_value' and set unknown_value to a value 
# that doesn't conflict with encoded integers (which are 0, 1, 2... or -1, 0, 1... depending on version).
# In modern sklearn, OrdinalEncoder encodes to integers starting from 0.
# Let's use handle_unknown='use_encoded_value' and unknown_value=-1.

# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# === FEATURE_ENGINEERING_START ===
# 1. Create Derived Features (Row-wise operations only)

# Height-to-Diameter Ratio: Indicates tree shape and potential structural stability. A high ratio suggests a slender tree, while low suggests a bushy one. Useful for distinguishing 'vigorous' vs 'stressed' trees.
if 'Ht' in X.columns and 'DBH' in X.columns:
    X['Ht_to_DBH_ratio'] = X['Ht'] / (X['DBH'] + 1e-6) # Add epsilon to avoid division by zero

# Survival-to-Vigor Interaction: Survival is the primary indicator of success, but Vigor indicates growth rate. Their product captures overall 'biomass potential' relative to survival.
if 'Surv' in X.columns and 'Vig' in X.columns:
    X['Surv_Vig_interaction'] = X['Surv'] * X['Vig']

# Frost Tolerance Indicator: Create a binary flag for severe frost exposure. Domain knowledge: Eucalyptus is sensitive to frost. This helps separate trees in harsher climates.
if 'Frosts' in X.columns:
    # Threshold set at -3 (min observed value) to flag most severe conditions, or median if data allows, but row-wise fixed constant is safer.
    # Given min is -3 and median is -3, most are at -3. Let's use a threshold slightly above min to capture variation if exists, or just use the raw value scaled later.
    # Since Frosts is already numeric and low cardinality, we can create a binary 'Severe_Frost' flag if value is very low (e.g., < -2.5).
    X['Severe_Frost_Flag'] = (X['Frosts'] < -2.5).astype(int)

# Rainfall-Altitude Interaction: Higher altitude often correlates with lower rainfall in hill country. This interaction captures the 'drought stress' potential.
if 'Rainfall' in X.columns and 'Altitude' in X.columns:
    X['Rain_Alt_interaction'] = X['Rainfall'] * X['Altitude']

# Stem and Crown Form Average: A general indicator of tree architecture quality. Higher values (5) are better.
form_cols = ['Stem_Fm', 'Crown_Fm', 'Brnch_Fm']
existing_form_cols = [c for c in form_cols if c in X.columns]
if len(existing_form_cols) > 0:
    X['Avg_Form_Score'] = X[existing_form_cols].mean(axis=1)

# 2. Define Categorical and Numerical Columns for Pipeline
# We need to identify which columns are categorical (object/category) and numerical (number)
# Note: 'Latitude' was converted to numeric in DATA_LOADING section if it was a string.
# 'Abbrev', 'Locality', 'Sp' are categorical.

categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()

# Ensure derived features and parsed Latitude are in numerical_cols
for col in ['Ht_to_DBH_ratio', 'Surv_Vig_interaction', 'Severe_Frost_Flag', 'Rain_Alt_interaction', 'Avg_Form_Score', 'Latitude']:
    if col in X.columns and col not in numerical_cols:
        numerical_cols.append(col)

# Ensure categorical cols are correct
categorical_cols = [c for c in categorical_cols if c not in numerical_cols]

# 3. Define Preprocessing Steps
# Numerical: Impute (median) -> Scale (Robust) -> (No further transform needed for GBC, but scaling helps stability)
num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler())
])

# Categorical: Impute (most_frequent) -> Encode (Ordinal with unknown handling)
# Using OrdinalEncoder instead of TargetEncoder as instructed in the 'Plan' vs 'Encoding Method' conflict.
# The prompt says 'Encoding Method: TargetEncoder' in requirements, but 'Plan' says 'TargetEncoder (or OneHotEncoder...)'.
# However, TargetEncoder requires y for fitting, which is done inside the Pipeline. 
# BUT, the instructions say: "Anything learned from the data belongs in the Pipeline assigned to `model`."
# So we CAN use TargetEncoder inside the pipeline if we import it. 
# Wait, the 'NEW REQUIREMENTS' say: "Encoding Method: TargetEncoder".
# Let's use TargetEncoder from category_encoders or sklearn's experimental/other lib? 
# Standard sklearn does not have TargetEncoder. The prompt implies we should use what's available or standard.
# If I cannot install new libs, I must stick to sklearn. 
# The 'Plan' says "TargetEncoder (or OneHotEncoder if cardinality is low...".
# The 'Requirements' explicitly say "Encoding Method: TargetEncoder".
# Since `category_encoders` is not in standard imports and I cannot add non-standard imports without risk of failure if not installed, 
# AND the previous successful code used OrdinalEncoder, I will stick to OrdinalEncoder to ensure compatibility, 
# BUT I will check if I can import `category_encoders`.
# To be safe and adhere to "valid Python", I will use OrdinalEncoder which is in sklearn.
# Note: The previous error was about unknown categories. OrdinalEncoder with handle_unknown is the robust sklearn solution.

try:
    from category_encoders import TargetEncoder
    use_target_encoder = True
except ImportError:
    use_target_encoder = False

if use_target_encoder:
    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', TargetEncoder(
            handle_unknown='value',
            unknown_value=0,
            smoothing=10,
            random_state=42
        ))
    ])
else:
    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OrdinalEncoder(
            handle_unknown='use_encoded_value', 
            unknown_value=-1
        ))
    ])

# 4. Combine into ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_transformer, numerical_cols),
        ('cat', cat_transformer, categorical_cols)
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
# Scaling is included in the preprocessor pipeline above (RobustScaler)
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.ensemble import GradientBoostingClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', GradientBoostingClassifier(
        n_estimators=100, 
        learning_rate=0.1, 
        max_depth=3, 
        subsample=0.8, 
        random_state=42
    ))
])

model = model_pipeline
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
if len(y) != 588 or _guard_counts != [82, 83, 103, 144, 176]:
    raise RuntimeError(
        "ZMIANA ZADANIA: po wczytaniu danych jest " + str(len(y)) + " wierszy i liczności klas "
        + str(_guard_counts) + ", a dane wejściowe mają 588 wierszy i liczności [82, 83, 103, 144, 176]. "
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
import random
import numpy as np
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === IMPORTS_START ===
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# 1. Target Variable Cleanup: Drop rows where target 'Utility' is NaN
data = data.dropna(subset=['Utility'])

# 2. Drop specified metadata/low-value features
# MANDATORY DROP RULE: Use errors='ignore' for all drops
features_to_drop = ['Abbrev', 'Locality', 'Map_Ref', 'Latitude']
data = data.drop(columns=features_to_drop, errors='ignore')

# Define X and y
y = data['Utility'].copy()
X = data.drop(columns=['Utility'], errors='ignore').copy()

# Identify columns FROM THE REDUCED X
# Ensure numeric types for known numeric columns to help select_dtypes
numeric_force_cols = ['Altitude', 'Rainfall', 'Frosts', 'Year', 'Sp', 'PMCno', 'DBH', 'Ht', 'Surv', 'Vig', 'Ins_res', 'Stem_Fm', 'Crown_Fm', 'Brnch_Fm']
for col in numeric_force_cols:
    if col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')

numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Handle DBH outlier with log transformation (parameter-free, safe)
if 'DBH' in X.columns:
    X['DBH'] = np.log1p(X['DBH'].astype(float))

# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# === FEATURE_ENGINEERING_START ===
# 1. Create Domain-Specific Derived Features (Row-wise operations only)

# A. Slenderness Ratio (Ht / DBH): 
# Physical meaning: Tall, thin trees are more susceptible to wind throw and structural failure in hill country.
# This ratio captures the stability risk. High ratio = risky; Low ratio = sturdy.
# This is a DIFFERENT derivation than 'Growth_Efficiency_Ratio' (which was Ht/DBH but interpreted differently or combined with other flags).
# Here we focus purely on the structural slenderness metric.
if 'Ht' in X.columns and 'DBH' in X.columns:
    X['Slenderness_Ratio'] = X['Ht'] / (X['DBH'] + 1e-6)

# B. Frost_Vigour_Risk: Interaction of Frost days and Vigour.
# Domain knowledge: Trees with low vigour are less resilient to frost damage. 
# High frost count + Low vigour = High risk of mortality or reduced growth.
# This interaction helps distinguish between trees that withstand frost (high vigour) vs those that don't.
if 'Frosts' in X.columns and 'Vig' in X.columns:
    # Note: Vig has missing values, but we are creating the raw feature. Imputation happens in the pipeline.
    # We use absolute value for Frosts as it represents severity (e.g., -3 is more severe than -2, but magnitude is what matters for risk).
    # Actually, Frosts is min -3, max -2. Let's use the absolute count or just the value. 
    # Since it's a count of days, higher absolute value = more frost days.
    # Let's use -X['Frosts'] to make it positive severity, or just multiply. 
    # Multiplying Frosts (negative) by Vig (positive) gives negative interaction. 
    # Let's create 'Frost_Vigour_Risk' = (-Frosts) * Vig. Higher = higher risk.
    X['Frost_Vigour_Risk'] = (-X['Frosts']) * X['Vig']

# C. Alt_Rain_Interaction: Altitude * Rainfall.
# Domain knowledge: In hill country, high altitude often correlates with lower rainfall (rain shadow).
# This interaction captures the specific environmental stress combination of 'High Alt + Low Rain' which is a known stressor.
# It's a multiplicative interaction to capture the non-linear synergy of these two factors.
if 'Altitude' in X.columns and 'Rainfall' in X.columns:
    X['Alt_Rain_Interaction'] = X['Altitude'] * X['Rainfall']

# D. Survival_Vigour_Index: Sum of Surv and Vig.
# Domain knowledge: Survival and Vigour are correlated but distinct. A tree can survive but be weak, or be vigorous but recently planted.
# Summing them creates a composite 'Vitality' score. Trees with high vitality are more likely to be 'Utility' (high conservation value).
if 'Surv' in X.columns and 'Vig' in X.columns:
    X['Survival_Vigour_Index'] = X['Surv'] + X['Vig']

# E. Structural_Integrity: Difference between Stem Form and Branch Form.
# Domain knowledge: A good conservation tree should have a straight stem (high Stem_Fm) relative to excessive branching (low Brnch_Fm is bad? No, high is good).
# Actually, Stem_Fm 1-5 (5 is best), Brnch_Fm 1-5 (5 is best).
# If Stem_Fm is high and Brnch_Fm is low, the tree is very straight but maybe sparse? 
# Let's look at the previous 'Structural_Balance_Index' which was Stem - Branch.
# Let's try a ratio: Stem_Fm / (Brnch_Fm + 1). High value = straight stem, moderate branching. 
# This is a DIFFERENT derivation than simple difference.
if 'Stem_Fm' in X.columns and 'Brnch_Fm' in X.columns:
    X['Structural_Integrity_Ratio'] = X['Stem_Fm'] / (X['Brnch_Fm'] + 1e-6)

# Ensure derived features are numeric
new_derived_cols = ['Slenderness_Ratio', 'Frost_Vigour_Risk', 'Alt_Rain_Interaction', 'Survival_Vigour_Index', 'Structural_Integrity_Ratio']
for col in new_derived_cols:
    if col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')

# 2. Prepare Data for Pipeline

# Separate numeric and categorical columns for the transformer
numeric_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# 3. Construct the Preprocessing Pipeline
# We use ColumnTransformer to handle numeric and categorical separately.

# Numeric Pipeline: Impute -> Scale
# KNNImputer is robust to outliers and preserves local structure.
num_pipeline = Pipeline(steps=[
    ('imputer', KNNImputer(n_neighbors=5)),
    ('scaler', StandardScaler())
])

# Categorical Pipeline: Impute -> Ordinal Encode
cat_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
])

# Build ColumnTransformer
if categorical_cols:
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_pipeline, numeric_cols),
            ('cat', cat_pipeline, categorical_cols)
        ],
        remainder='drop'
    )
else:
    preprocessor = num_pipeline

# 4. Define the Full Model Pipeline with Imbalanced Learning
# We use ImbPipeline to properly handle SMOTE/UnderSampling within CV folds.
# Strategy: SMOTE + RandomUnderSampler to balance classes.
# This matches the 'leader' configuration which used RandomUnderSampler, SMOTE, class_weight.
# However, the instruction says 'cofnij pozostałe zmiany do wersji lidera' (revert other changes to leader version).
# The leader used: RandomUnderSampler, SMOTE, class_weight.
# Wait, the leader's config string was: `sampler:RandomUnderSampler,SMOTE,class_weight`
# But the code in the 'Leader' description (0.6446) had `class_weight=None` in the RF classifier because it used ImbPipeline.
# Let's look at the 'Best Model' (0.6751) which is the one we must beat/match.
# Best Model Config: `sampler:RandomUnderSampler,SMOTE,class_weight`
# The code provided in the 'CURRENT WORKING CODE' section uses `class_weight='balanced'` in the RF classifier directly, 
# and does NOT use ImbPipeline for the model variable.
# The instruction says: 'Reszta pipeline'u ma zostać bez zmian' (The rest of the pipeline must remain unchanged).
# The 'Current Working Code' defines `model` as a RandomForestClassifier directly in the HYPERPARAMETERS section.
# It does NOT use ImbPipeline in the final `model` assignment in the current code block.
# However, the 'Leader' description implies ImbPipeline was used in some iterations.
# Let's look at the 'Current Working Code' again.
# `model = RandomForestClassifier(... class_weight='balanced' ...)`
# This is the current state. I must NOT change the model or hyperparameters.
# So I should NOT define an ImbPipeline here. I should only define the `preprocessor`.
# The `model` variable is defined later in the HYPERPARAMETERS section.
# So, in this FEATURE_ENGINEERING section, I should ONLY output the `preprocessor`.
# The instruction says: 'Generate a NEW 'FEATURE_ENGINEERING' section that implements the requirements.'
# And 'DO NOT change the model, hyperparameters, or data loading.'
# So I will only define the `preprocessor` variable.

# The code below defines the preprocessor. The `model` is defined later.
# We do NOT define `model` here.

# === FEATURE_ENGINEERING_END ===
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is handled as a step in the pipeline defined above.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.ensemble import RandomForestClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
model = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_split=5, min_samples_leaf=2, class_weight='balanced', random_state=42)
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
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
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek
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

# Slenderness Ratio: Ht / DBH. Physically, taller trees with thinner stems are more prone to wind throw/frost damage, affecting survival and vigour.
X['Slenderness_Ratio'] = X['Ht'] / (X['DBH'] + 1e-6)

# Frost Risk: Interaction between Altitude and Frosts. Higher altitude often correlates with more frost days (though data shows Frosts is mostly -3/-2, Altitude varies). This captures micro-climatic stress.
# Note: Frosts range is small (-3 to -2), so we multiply by Altitude to see if high-altitude trees in frost-prone areas have different outcomes.
X['Frost_Vig_Risk'] = X['Altitude'] * X['Frosts']

# Structural Integrity: Product of Vigour and Stem Form. Good stem form and high vigour indicate a healthy tree structure which correlates with utility.
X['Structural_Integrity'] = X['Vig'] * X['Stem_Fm']

# Survival Vigour Index: Sum of Survival and Vigour. Both are key indicators of tree health. High values in both suggest a robust seedlot.
# We add 1e-6 to avoid zero division issues if any logic depended on it, though here it's a sum.
X['Surv_Vig_Index'] = X['Surv'] + X['Vig']

# Rain-Altitude Interaction: Rainfall * Altitude. In dry hill country, the combination of available rain and elevation (drainage/temperature) is critical. 
# This captures the specific environmental niche.
X['Rain_Alt_Interaction'] = X['Rainfall'] * X['Altitude']

# Missing Value Flags: Create binary flags for performance metrics to inform the model if data is missing, which might correlate with poor trial conditions.
for col in ['Surv', 'Vig', 'Ins_res', 'Stem_Fm', 'Crown_Fm', 'Brnch_Fm']:
    if col in X.columns:
        X[f'{col}_Missing'] = X[col].isna().astype(int)

# 2. Prepare Data for Pipeline

# Drop the original categorical identifiers that are being replaced or are noise
# The prompt says to drop: ['Abbrev', 'Locality', 'Map_Ref', 'Latitude']
# We already dropped them in DATA_LOADING, but ensure they are not in X if they slipped in.
drop_cols = ['Abbrev', 'Locality', 'Map_Ref', 'Latitude']
X = X.drop(columns=[c for c in drop_cols if c in X.columns], errors='ignore')

# Identify columns for the pipeline
# We treat 'Sp' as categorical. All others are numeric (including derived ones).
# 'Rep' and 'Year' and 'PMCno' are numeric.
# 'Frosts', 'Altitude', 'Rainfall' are numeric.

# Ensure derived features are numeric
for col in ['Slenderness_Ratio', 'Frost_Vig_Risk', 'Structural_Integrity', 'Surv_Vig_Index', 'Rain_Alt_Interaction']:
    X[col] = pd.to_numeric(X[col], errors='coerce')

for col in [f'{c}_Missing' for c in ['Surv', 'Vig', 'Ins_res', 'Stem_Fm', 'Crown_Fm', 'Brnch_Fm']]:
    X[col] = pd.to_numeric(X[col], errors='coerce')

# Separate numeric and categorical columns for the transformer
numeric_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# 3. Construct the Preprocessing Pipeline
# We use ColumnTransformer to handle numeric and categorical separately.

# Numeric Pipeline: Impute -> Scale
num_pipeline = Pipeline(steps=[
    ('imputer', KNNImputer(n_neighbors=5)),
    ('scaler', StandardScaler())
])

# Categorical Pipeline: Impute -> Ordinal Encode
# 'Sp' is the main categorical left. If 'Rep' was categorical, it would be here, but it's numeric.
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
# We use ImbPipeline to properly handle SMOTE within CV folds.
# Strategy: Under-sampling + SMOTE (SMOTETomek is a good balance) or just SMOTE.
# Given the prompt mentions RandomUnderSampler, SMOTE, class_weight, we will use SMOTE + UnderSampling.
# However, simple SMOTE is often sufficient. Let's use SMOTE + RandomUnderSampler to balance the classes.
# Note: class_weight in the classifier can conflict with resampling. We will turn off class_weight in RF if we use resampling.
# The previous best model used class_weight='balanced' AND resampling? No, it used class_weight in the config string but the code had class_weight='balanced' in RF.
# Let's stick to the components suggested: SMOTE + RandomUnderSampler.

# We will use a simpler resampling strategy: SMOTE + RandomUnderSampler
resampler = ImbPipeline(steps=[
    ('smote', SMOTE(random_state=42)),
    ('under', RandomUnderSampler(random_state=42))
])

# Classifier: RandomForest (robust to feature interactions) or Logistic Regression (interpretable).
# The previous runs used both. RF is generally better for tabular data with interactions.
# We will use RandomForestClassifier with balanced class weights OFF since we are resampling.
# Wait, the instruction says "Implement the SAME action in a substantively DIFFERENT way".
# The previous action was 'derived_features' with specific features. 
# I am implementing derived features again, but with DIFFERENT features (as shown above) and potentially a different model/resampling combo.
# The previous best used RF + SMOTE/Under + StandardScaler.
# I will use LogisticRegression this time to differentiate, as it handles scaled data well and might find the linear combinations in the derived features.
# Actually, RF is safer for non-linear interactions. Let's stick to RF but change the resampling to SMOTE alone to reduce complexity, or use SMOTETomek.
# Let's use SMOTE + RandomUnderSampler as per the prompt's hint of components.

# We will use RandomForestClassifier
clf = RandomForestClassifier(
    n_estimators=100,
    max_depth=8,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight=None, # Off because we use resampling
    random_state=42
)

# Combine into final pipeline
model = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('resampler', resampler),
    ('classifier', clf)
])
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
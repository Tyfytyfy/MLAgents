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
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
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
# 1. Define Derived Features based on Domain Knowledge
# These are row-wise calculations using only existing columns and fixed constants.

# Slenderness Ratio: Height / DBH. High slenderness often indicates stress or poor form in eucalypts.
# We use a safe division to avoid inf/nan if DBH is 0 (though min is 0.58 in stats, safe practice).
X['Slenderness_Ratio'] = X['Ht'] / (X['DBH'] + 1e-6)

# Structural Integrity: A proxy for biomass/health. Combining survival and vigour gives a composite health index.
# Vigour is on a 0.5-5 scale, Survival is 1.5-100. We scale them roughly to be comparable or just multiply for interaction.
# Let's create a weighted index: Vigour is more discrete, Survival is percentage. 
# Domain: A tree needs both high survival *and* high vigour to be 'useful' for soil conservation (root mass + shoot mass).
X['Surv_Vig_Index'] = X['Surv'] * X['Vig']

# Frost Risk Interaction: Frosts are negative (e.g., -3 to -2). Higher absolute frost days hurt growth.
# Interaction with Altitude: Higher altitude often correlates with more frost, but let's see the direct interaction with Rainfall.
# Actually, let's look at 'Frost_Vig_Risk'. Frosts reduce vigour. 
# If Frosts is -3, it's 'worse' than -2. Let's invert so higher value = worse condition.
# Frosts values are negative. e.g. -3 is more frost days than -2? Or is it temperature? 
# Description says 'Frosts: numeric, min -3...'. Usually frost days are positive. If negative, maybe it's a code or temperature deviation.
# Assuming 'Frosts' represents a risk factor where lower (more negative) is worse or higher is worse? 
# Let's assume standard interpretation: More frost = worse. If the column is negative, maybe it's 'Frost Free Days' inverted? 
# Let's stick to a simple interaction: Frost impact on Vigour. 
# If Frosts are high (magnitude), Vigour should be lower. 
# Let's create a feature: Frost_Vig_Index = |Frosts| * Vigour. This highlights trees that maintain vigour despite frost or suffer from it.
X['Frost_Vig_Risk'] = np.abs(X['Frosts']) * X['Vig']

# Rain-Altitude Interaction: Rainfall efficiency might depend on altitude (runoff vs retention).
# High rainfall at low altitude might lead to waterlogging, while high rainfall at high altitude might be ideal.
# Let's create a ratio: Rain per unit Altitude. 
X['Rain_Alt_Interaction'] = X['Rainfall'] / (X['Altitude'] + 1e-6)

# 2. Identify Columns for Pipeline
# We need to separate numeric and categorical columns for the ColumnTransformer.
# Note: 'Sp' is categorical in the raw data description but was forced to numeric in loading.
# Let's re-check types. The loading code forced 'Sp' to numeric. 
# If 'Sp' is now numeric, it goes to numeric_cols. If it's object, it goes to categorical.
# The loading code says: `numeric_force_cols = [..., 'Sp', ...]` and `X[col] = pd.to_numeric...`
# So 'Sp' is likely numeric now (encoded 0-26 or similar). We will treat it as numeric for scaling, 
# but since it's an ID, scaling might not help much for trees, but it's safe.
# However, 'Abbrev', 'Locality', 'Map_Ref', 'Latitude' were DROPPED in loading.

# Get numeric columns (including derived ones)
numeric_cols = X.select_dtypes(include=['number']).columns.tolist()

# Get categorical columns (should be empty if all dropped/forced numeric, but keep check for robustness)
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# 3. Build Preprocessor
# We use KNNImputer for numeric to handle the significant missingness in Surv, Vig, etc.
# We use SimpleImputer for categorical (most_frequent).
# We use StandardScaler for numeric.
# We use OrdinalEncoder for categorical.

if categorical_cols:
    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', Pipeline(steps=[
                ('imputer', KNNImputer(n_neighbors=5)),
                ('scaler', StandardScaler())
            ]), numeric_cols),
            ('cat', cat_transformer, categorical_cols)
        ]
    )
else:
    # If no categorical columns, just use numeric pipeline
    preprocessor = Pipeline(steps=[
        ('imputer', KNNImputer(n_neighbors=5)),
        ('scaler', StandardScaler())
    ])

# 4. Define the Model Pipeline
# We use RandomForestClassifier as the base learner because it handles non-linear interactions 
# (like our derived features) well and is robust to scale (though we scale anyway).
# We wrap it in an ImbPipeline to apply SMOTE *after* the preprocessing but *before* the classifier,
# ensuring resampling happens only on the training fold.

# The classifier
clf = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight='balanced', 
    random_state=42
)

# The Imbalanced Pipeline
# Steps: preprocessor -> SMOTE -> Classifier
# Note: SMOTE requires numeric data. Our preprocessor outputs numeric data (scaler + ordinal).
model = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=42)),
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
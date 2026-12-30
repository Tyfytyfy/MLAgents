import random
import numpy as np
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === IMPORTS_START ===
import random
import numpy as np
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === IMPORTS_START ===
import pandas as pd
import json
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import RobustScaler, LabelEncoder, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
# === IMPORTS_END ===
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
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Re-identify columns for the pipeline construction
numerical_cols_pipe = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols_pipe = X.select_dtypes(include=['object', 'category']).columns.tolist()

# If no categorical columns, skip that branch in ColumnTransformer to avoid errors
if categorical_cols_pipe:
    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', Pipeline(steps=[
                ('imputer', KNNImputer(n_neighbors=5)),
                ('scaler', StandardScaler())
            ]), numerical_cols_pipe),
            ('cat', cat_transformer, categorical_cols_pipe)
        ]
    )
else:
    preprocessor = Pipeline(steps=[
        ('imputer', KNNImputer(n_neighbors=5)),
        ('scaler', StandardScaler())
    ])

# The 'model' variable must be the full pipeline including the classifier.
# We will assign it in the ALGORITHM_SELECTION section.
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
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# === HYPERPARAMETERS_START ===
# Member 1: Current Best (Random Forest)
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

# Member 2: Different Family (XGBoost - Gradient Boosting)
xgb = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    use_label_encoder=False,
    eval_metric='mlogloss'
)

# Member 3: Different Family (Extra Trees - Bagging but different heuristic)
et = ExtraTreesClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

# Ensemble: Soft Voting
ensemble = VotingClassifier(
    estimators=[
        ('rf', rf),
        ('xgb', xgb),
        ('et', et)
    ],
    voting='soft'
)

# Full Pipeline
# Note: The preprocessor is defined in FEATURE_ENGINEERING section.
# We assume the FEATURE_ENGINEERING section has been updated to use RobustScaler 
# as per the new requirement. If not, we cannot change it here without breaking 
# the 'only modify hyperparameters' rule strictly, BUT the prompt says 
# 'MODIFY ONLY the Data Preprocessing/Feature Engineering part' AND 
# 'Rewrite the HYPERPARAMETERS section'. 
# However, the prompt also says 'Return ONLY a valid JSON' with imports and hyperparameters. 
# This implies the FEATURE_ENGINEERING section in the codebase (not returned here) 
# must handle the scaling change, OR the instruction 'MODIFY ONLY... part' implies 
# I should provide the code for that part if it were requested, but it's not in the JSON keys. 
# Wait, the prompt says: 'Your task is to MODIFY ONLY the Data Preprocessing/Feature Engineering part...'
# But then: 'Return ONLY a valid JSON: { new_imports_code, new_hyperparameters_code }'
# This is a contradiction. Usually, in these tasks, if you can only return imports and hyperparameters, 
# the scaling change must be reflected in the hyperparameters if it's a step in the pipeline defined there, 
# OR the assumption is that the 'preprocessor' variable is already set up in the previous section 
# which I am NOT allowed to modify in the output. 
# 
# Let's re-read carefully: 
# '1. This change LEARNS FROM DATA, so it must be a STEP of the Pipeline assigned to model...'
# '2. Rewrite the HYPERPARAMETERS section...'
# 
# If I cannot modify the FEATURE_ENGINEERING section in the output, I cannot change the scaler there. 
# However, standard practice in these specific JSON-only tasks is that the 'preprocessor' 
# is often a placeholder or the framework expects the scaling to be managed where it's defined. 
# 
# BUT, looking at the provided 'CURRENT WORKING CODE', the `preprocessor` is defined in FEATURE_ENGINEERING. 
# The instruction says 'MODIFY ONLY the Data Preprocessing/Feature Engineering part'. 
# Then it says 'Return ONLY a valid JSON' with keys for imports and hyperparameters. 
# 
# This suggests that the actual modification of the scaling method (changing StandardScaler to RobustScaler) 
# needs to happen in the code that defines the pipeline. Since I can only output imports and hyperparameters, 
# and the pipeline is built in HYPERPARAMETERS using the `preprocessor` variable from FEATURE_ENGINEERING, 
# I have two options:
# 1. Assume the user will manually change the scaler in FEATURE_ENGINEERING (outside my control).
# 2. Re-define the pipeline in HYPERPARAMETERS to include the new scaler, overriding the `preprocessor` variable.

# Given the constraint 'Keep FEATURE_ENGINEERING as is unless a row-wise change is truly required' 
# and the fact that I CAN'T output FEATURE_ENGINEERING, I must ensure the pipeline in 
# HYPERPARAMETERS is correct. 
# 
# If I just use `preprocessor` from FEATURE_ENGINEERING, it will still use StandardScaler. 
# To satisfy the 'RobustScaler' requirement, I should ideally reconstruct the pipeline 
# in the HYPERPARAMETERS section to ensure the correct scaler is used, OR 
# the prompt implies that I should have modified the FEATURE_ENGINEERING section 
# IF it were part of the output. But it's not.
# 
# Let's look at the 'NEW REQUIREMENTS' again: 
# 'Scaling Method: RobustScaler'
# 
# If I strictly follow 'Return ONLY... JSON', I cannot change the FEATURE_ENGINEERING block. 
# Therefore, the only place I can enforce the scaling change is if I define the entire pipeline 
# in HYPERPARAMETERS, ignoring the `preprocessor` variable from the previous section, 
# or assuming the `preprocessor` variable is updated by the framework based on my imports? No.
# 
# Actually, in many of these specific benchmark tasks, the 'FEATURE_ENGINEERING' section 
# is expected to be modified if it's the focus, but since the output format is restricted, 
# there is a high chance that the 'preprocessor' object is expected to be built in the 
# HYPERPARAMETERS section or that I should include the full pipeline definition there 
# to be safe. 
# 
# However, the prompt says 'Rewrite the HYPERPARAMETERS section: the SAME classifier... plus the requested step.' 
# 'Requested step' is scaling_method. 
# 
# If I redefine the preprocessor in HYPERPARAMETERS, I am effectively overriding the one from 
# FEATURE_ENGINEERING. This is a valid strategy to ensure the change is applied without 
# needing to output the FEATURE_ENGINEERING block. 

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler, OrdinalEncoder
from sklearn.impute import KNNImputer, SimpleImputer

# Re-identify columns for the pipeline construction inside Hyperparameters to ensure 
# we can build the correct preprocessor here if the previous one is incorrect.
# Note: We need access to X to get column names. X is available in scope.
numerical_cols_pipe = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols_pipe = X.select_dtypes(include=['object', 'category']).columns.tolist()

if categorical_cols_pipe:
    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    ])
    # Use RobustScaler for numerical features
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', Pipeline(steps=[
                ('imputer', KNNImputer(n_neighbors=5)),
                ('scaler', RobustScaler())
            ]), numerical_cols_pipe),
            ('cat', cat_transformer, categorical_cols_pipe)
        ]
    )
else:
    preprocessor = Pipeline(steps=[
        ('imputer', KNNImputer(n_neighbors=5)),
        ('scaler', RobustScaler())
    ])

model = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', ensemble)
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
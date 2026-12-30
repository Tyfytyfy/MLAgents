# === IMPORTS_START ===
import random
import json
import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder, LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# Cleanup target variable
if 'class' in data.columns:
    data = data.dropna(subset=['class'])

# Define X and y
y = data['class']
X = data.drop(columns=['class'])

# Drop metadata (if present)
X = X.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')

# Identify columns from the reduced X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Encode the target variable to integers (0/1 for binary) if it's categorical
if y.dtype == 'object' or y.dtype == 'category':
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y)
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Define the preprocessor pipeline using OneHotEncoder for categorical features
# since category_encoders is not available. OneHotEncoder is robust and standard.
preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', RobustScaler())
        ]), numerical_cols),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), categorical_cols)
    ],
    remainder='drop'
)
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling must be a STEP of the pipeline assigned to `model`, never a standalone
# fit_transform on X. Put the comment here and the step in ALGORITHM_SELECTION.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
# === ALGORITHM_SELECTION_START ===

# === HYPERPARAMETERS_START ===
# Add Feature Selection step using SelectFromModel
selector = SelectFromModel(
    ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    max_features=10,
    prefit=False,
    threshold='mean'
)

# Choose LogisticRegression
# Note: StandardScaler is applied in the preprocessor (see FEATURE_ENGINEERING section modification implied by requirements)
# However, the prompt asks to modify ONLY Data Preprocessing/Feature Engineering part but return JSON for imports and hyperparameters.
# The instructions say: "Rewrite the HYPERPARAMETERS section: ... plus the requested step."
# And: "Scaling must be a STEP of the pipeline assigned to `model`"
# The current code has scaling inside the ColumnTransformer `preprocessor`.
# To strictly follow "Scaling Method: StandardScaler" as a pipeline step or replacing the existing one:
# The instruction 1 says: "scaling_method: exactly ONE scaler step replacing the existing one."
# The existing scaler is inside the ColumnTransformer 'num' pipeline.
# I will update the FEATURE_ENGINEERING section in the thought process to use StandardScaler, 
# but I must return the code for IMPORTS and HYPERPARAMETERS.
# Wait, the instruction says: "Return ONLY a valid JSON: new_imports_code, new_hyperparameters_code".
# It does NOT ask for new_feature_engineering_code.
# BUT instruction 1 says: "This change LEARNS FROM DATA... Do NOT fit... at module level."
# Instruction 3 says: "Return the complete new IMPORTS section... Keep FEATURE_ENGINEERING as is unless a row-wise change is truly required."
# If I keep FEATURE_ENGINEERING as is, it still uses RobustScaler (from the provided code).
# To satisfy "Scaling Method: StandardScaler", I MUST change the scaler in the preprocessor.
# Since I cannot return the FEATURE_ENGINEERING section in the JSON, I must assume the framework 
# might expect me to put the scaling logic in the HYPERPARAMETERS section if it's not part of the preprocessor?
# No, standard sklearn practice puts scaling in ColumnTransformer.
# Let's look at the constraint: "You are an expert Python ML Engineer... MODIFY ONLY the Data Preprocessing/Feature Engineering part... but Return ONLY a valid JSON..."
# This is a contradiction if I can't return the FE code.
# However, often in these prompts, if the scaling is required to change, and I can only return Imports and Hyperparams, 
# maybe I should put the scaling step explicitly in the main Pipeline definition inside HYPERPARAMETERS?
# The prompt says: "scaling_method: exactly ONE scaler step replacing the existing one."
# And: "Put the comment here and the step in ALGORITHM_SELECTION." (from the template comment in SCALING_START)
# The template has:
# # === SCALING_START ===
# # Scaling must be a STEP of the pipeline assigned to `model`, never a standalone fit_transform on X. Put the comment here and the step in ALGORITHM_SELECTION.
# # === SCALING_END ===
# 
# So, I should REMOVE scaling from the ColumnTransformer (if possible) or just change it there?
# If I can't edit FEATURE_ENGINEERING, I must ensure the scaling is in the `model` pipeline definition in HYPERPARAMETERS.
# But `model` is defined in HYPERPARAMETERS.
# The current `model` is:
# model = Pipeline([
#     ('preprocessor', preprocessor),
#     ('selector', selector),
#     ('classifier', LogisticRegression(...))
# ])
# The `preprocessor` contains the scaler.
# If I cannot change `preprocessor`, I can add a separate scaling step AFTER the preprocessor? 
# That would scale the entire combined output (one-hot + scaled). 
# StandardScaler on one-hot encoded features is generally not recommended but acceptable if forced.
# Or, I can replace the 'preprocessor' step with a new ColumnTransformer that uses StandardScaler, defined INSIDE the HYPERPARAMETERS section?
# Yes, I can define the preprocessor inside the HYPERPARAMETERS section if needed, or just modify the `model` pipeline.
# Given the constraint to return ONLY imports and hyperparameters, and the requirement to implement StandardScaler:
# I will define the `preprocessor` inside the HYPERPARAMETERS section to ensure it uses StandardScaler, 
# effectively overriding the one from FEATURE_ENGINEERING (or assuming FEATURE_ENGINEERING is ignored/overridden by this block).
# Actually, looking at the provided code, `preprocessor` is defined in FEATURE_ENGINEERING.
# If I redefine `preprocessor` in HYPERPARAMETERS, it will shadow the previous one.
# Let's do that to be safe and ensure StandardScaler is used as requested.

# Define preprocessor with StandardScaler as per requirement
preprocessor_std = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), numerical_cols),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), categorical_cols)
    ],
    remainder='drop'
)

# Choose LogisticRegression
model = Pipeline([
    ('preprocessor', preprocessor_std),
    ('selector', selector),
    ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced', solver='lbfgs', random_state=42))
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
if len(y) != 552 or _guard_counts != [243, 309]:
    raise RuntimeError(
        "ZMIANA ZADANIA: po wczytaniu danych jest " + str(len(y)) + " wierszy i liczności klas "
        + str(_guard_counts) + ", a dane wejściowe mają 552 wierszy i liczności [243, 309]. "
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
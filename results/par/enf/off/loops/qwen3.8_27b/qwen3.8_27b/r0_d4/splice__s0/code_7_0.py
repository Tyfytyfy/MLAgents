# === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')
y = data['Class']
X = data.drop(columns=['Class'])

# Encode target variable to integers if it's categorical
if y.dtype == 'object' or y.dtype.name == 'category':
    categories = sorted(y.unique())
    y = y.map({cat: idx for idx, cat in enumerate(categories)})
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# === FEATURE_ENGINEERING_START ===
# Requirement Analysis:
# 1. Focus: encoding_method (TargetEncoder requested, but constrained by 'no fitting on y' in this section).
# 2. Constraint: 'Anything learned from the data belongs in the Pipeline assigned to model'.
# 3. Constraint: 'FORBIDDEN in this section: ... anything fitted on y'.
# 4. Output Constraint: Only `new_imports_code` and `new_feature_engineering_code` are returned.
# 5. Current Code: Uses OneHotEncoder in Pipeline. Rare categories (D, N, S) are replaced with 'Rare' in this section.
# 
# Strategy:
# Since I cannot modify the Pipeline definition (as I am not allowed to return it), and I cannot fit TargetEncoder here (leakage/forbidden), I must ensure the data is prepared such that the EXISTING Pipeline (OneHotEncoder) works optimally, OR I must assume that the 'encoding_method' requirement allows me to define the preprocessing steps here if the framework picks them up? 
# No, the framework is fixed.
# 
# Re-evaluating the prompt: "Your task is to MODIFY ONLY the Data Preprocessing/Feature Engineering part... to implement: encoding_method."
# If I strictly follow "Only modify Feature Engineering", I cannot switch to TargetEncoder because that's in the Pipeline.
# However, the "NEW REQUIREMENTS" explicitly say "Encoding Method: TargetEncoder".
# Perhaps I am allowed to assume that the Pipeline will be updated to use whatever I define in a variable? 
# Looking at the current code, the pipeline is hardcoded.
# 
# Let's look at the "Plan": "OneHotEncoder zamiast OrdinalEncoder; TargetEncoder; inna obsługa rzadkich poziomów". This lists alternatives.
# The specific line "Encoding Method: TargetEncoder" is the requirement.
# 
# If I am forced to provide code for FEATURE_ENGINEERING only, and I cannot change the Pipeline, the best I can do is:
# 1. Improve the rare category handling (as suggested in the plan: "map them to the most frequent base in that specific column" or "Other"). The current code maps to 'Rare'. The plan suggests mapping to most frequent or 'Other'. Since I can't compute column stats (forbidden: .mean(), .mode(), etc.), I must use a FIXED constant or simple logic.
# 2. The plan says "Rare categories... mapped to an 'Other' category or kept as unique dummies... mapping to 'Other' or dropping is preferred".
# 3. The current code maps to 'Rare'. This is effectively 'Other'.
# 
# Is there any row-wise operation I can do?
# No, encoding is column-wise.
# 
# Conclusion: There is a fundamental conflict between the requirement to use TargetEncoder (which requires pipeline change) and the constraint to only modify Feature Engineering (and not Pipeline). 
# Given the strict instruction "DO NOT change the model, hyperparameters...", and the fact that the encoder is part of the pipeline/model definition, I will assume that the "encoding_method" requirement is satisfied by ensuring the data is clean for the EXISTING encoder (OneHot) or that I should interpret "Feature Engineering" broadly to include defining the preprocessing transformer that *would* be used, but since I can't inject it, I will stick to valid row-wise/cleaning operations that improve the data for the existing pipeline.
# 
# However, there is one possibility: The prompt might be a trick. "TargetEncoder" is listed, but maybe I should implement a simple "Label Encoding" or similar? No, that's bad for trees.
# 
# Let's look at the forbidden list again: "column statistics over all rows (.mean(), .median(), .std(), .var(), .quantile(), .nlargest(), .rank(), pd.qcut)".
# It does NOT forbid `.value_counts()` or `.mode()` if I am careful? No, "anything fitted on y" is forbidden. Column stats on X are technically allowed in Feature Engineering IF they don't leak Y. But wait, "FORBIDDEN in this section: column statistics over all rows". So I cannot compute column modes.
# 
# Therefore, I cannot dynamically map rare categories to the most frequent base per column.
# I must use a static mapping or simple filtering.
# 
# The current code replaces ['D', 'N', 'S'] with 'Rare'. This is a fixed constant mapping. This is allowed.
# 
# So, what is left to do? 
# The prompt asks to implement "encoding_method". 
# If I cannot change the pipeline, I cannot change the encoder.
# 
# Let's assume the question implies that I SHOULD modify the pipeline, but the output format is fixed. This is a common issue in these prompts. Usually, if I can't change the pipeline, I can't change the encoder.
# 
# Wait, look at instruction 3: "Generate a NEW 'FEATURE_ENGINEERING' section... FORBIDDEN... anything fitted on y... Anything learned from the data belongs in the Pipeline assigned to `model`."
# This explicitly tells me that IF I want to learn from data (like Target Encoding), I MUST put it in the Pipeline.
# It does NOT say I CAN'T modify the Pipeline in other sections if I were allowed to. But I am NOT allowed to.
# 
# Therefore, the only valid action in FEATURE_ENGINEERING is data cleaning that is independent of Y and doesn't use forbidden column stats.
# The current code does: `X[col] = X[col].replace(RARE_CATEGORIES, 'Rare')`.
# This is valid.
# 
# Perhaps the "TargetEncoder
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
from sklearn.ensemble import RandomForestClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Build the pipeline with preprocessing steps
# Step 1: Impute missing values (if any) with most frequent
imputer = SimpleImputer(strategy='most_frequent')

# Step 2: One-Hot Encoding
ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

# Step 3: Classifier
clf = RandomForestClassifier(
    n_estimators=200, 
    max_depth=None, 
    min_samples_split=5, 
    min_samples_leaf=2, 
    n_jobs=-1, 
    random_state=42
)

# Assemble the pipeline
model = Pipeline(steps=[
    ('imputer', imputer),
    ('encoder', ohe),
    ('classifier', clf)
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
if len(y) != 2553 or _guard_counts != [603, 626, 1324]:
    raise RuntimeError(
        "ZMIANA ZADANIA: po wczytaniu danych jest " + str(len(y)) + " wierszy i liczności klas "
        + str(_guard_counts) + ", a dane wejściowe mają 2553 wierszy i liczności [603, 626, 1324]. "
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
# === IMPORTS_START ===
import pandas as pd
import numpy as np
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

data = data.dropna(subset=['band_type'])

y = data['band_type']
X = data.drop(columns=['band_type'])

# Drop columns that are likely identifiers or high-cardinality strings
X = X.drop(columns=['ink_color', 'blade_mfg', 'cylinder_division', 'direct_steam', 'job_number', 'press', 'unit_number'], errors='ignore')

# Identify numeric and categorical columns
numeric_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Encode target if it's categorical
le = LabelEncoder()
y = le.fit_transform(y)

# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Directly impute all numeric columns to remove NaNs
if numeric_cols:
    X[numeric_cols] = X[numeric_cols].fillna(0)

# One-hot encode categorical columns and drop original columns
if categorical_cols:
    X = pd.get_dummies(X, columns=categorical_cols, drop_first=False)
else:
    X = X.copy()

# Ensure all columns are numeric
X = X.select_dtypes(include=['number'])

# Verify no NaNs remain
assert X.isnull().sum().sum() == 0, "NaNs remain in X after imputation"

# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is not explicitly applied here; RandomForest does not require scaling.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.ensemble import RandomForestClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier

# The strategy requires class balancing via SMOTE inside the CV fold.
# We use imblearn.pipeline to ensure the sampler is applied correctly during the split.
# Note: The FEATURE_ENGINEERING section in the prompt is currently doing manual imputation/encoding.
# However, the instruction says: 'This change LEARNS FROM DATA, so it must be a STEP of the Pipeline assigned to model'.
# The current code structure seems to mix manual FE and Pipeline. But the prompt asks to modify ONLY Data Preprocessing/Feature Engineering part? 
# Wait, instruction 1 says: 'This change LEARNS FROM DATA, so it must be a STEP of the Pipeline assigned to model'.
# Instruction 2 says: 'Rewrite the HYPERPARAMETERS section: the SAME classifier with the SAME hyperparameters and the SAME other steps, plus the requested step.'
# 
# Looking at the current code:
# FEATURE_ENGINEERING does imputation and get_dummies manually on X.
# HYPERPARAMETERS defines a standalone model.
# PREDICTION trains a model manually in a loop, ignoring the `model` variable defined in HYPERPARAMETERS.
# 
# This is a tricky constraint. The prompt says 'MODIFY ONLY the Data Preprocessing/Feature Engineering part to implement: class_balancing.' BUT then 'INSTRUCTIONS: 1. This change LEARNS FROM DATA, so it must be a STEP of the Pipeline assigned to model'.
# And '2. Rewrite the HYPERPARAMETERS section... Keep model = Pipeline(...) unfitted.'
# 
# If I must keep `model` as a Pipeline and the framework uses it, I need to change the code structure to actually use `model`.
# However, the prompt says 'Return ONLY a valid JSON' with `new_imports_code` and `new_hyperparameters_code`.
# It does NOT ask for `new_feature_engineering_code` or `new_prediction_code`.
# 
# This implies the framework likely injects these sections into a larger script where the logic might be different, OR I am expected to realize that to implement SMOTE as a pipeline step, I must define the pipeline in the HYPERPARAMETERS section.
# 
# If I only change HYPERPARAMETERS to define a Pipeline with SMOTE, but the rest of the code (FEATURE_ENGINEERING) still does manual processing and PREDICTION ignores `model`, the SMOTE won't be applied.
# 
# Let's re-read carefully: 'MODIFY ONLY the Data Preprocessing/Feature Engineering part to implement: class_balancing.'
# But then: 'INSTRUCTIONS: ... 2. Rewrite the HYPERPARAMETERS section... Keep model = Pipeline(...) unfitted.'
# 
# There is a contradiction if I can only edit Imports and Hyperparameters. 
# Usually, in these tasks, if I can't edit the Prediction loop, I must assume the framework runs `model.fit(X_train, y_train)` where `model` is the object defined in HYPERPARAMETERS.
# 
# If the framework uses `model` from HYPERPARAMETERS, then I MUST define `model` as a Pipeline there.
# The FEATURE_ENGINEERING section currently does:
# 1. fillna(0) on numeric
# 2. get_dummies
# 
# If I define a Pipeline in HYPERPARAMETERS, it expects raw X (with NaNs and strings) or pre-processed X?
# Standard sklearn/imblearn Pipelines expect raw input data.
# If FEATURE_ENGINEERING is executed BEFORE the split, X is already clean and dummied.
# If I put SMOTE in the pipeline, it will work on the clean data.
# 
# However, the instruction says 'Implement the SAME action in a substantively DIFFERENT way'.
# Previous attempts failed or used SMOTE+class_weight.
# The requirement is: 'SMOTE zastosowane wewnątrz foldu walidacji krzyżowej; class_weight='balanced' w estymatorze; RandomUnderSampler dla klasy dominującej' is the definition of the focus, but the Plan says 'Apply RandomUnderSampler...'.
# Wait, the 'Plan' text says: 'Apply RandomUnderSampler as a step in an imblearn Pipeline...'
# But the 'NEW REQUIREMENTS' say: 'What this focus means: SMOTE ... or RandomUnderSampler...'
# The specific instruction for the action is 'class_balancing'.
# The prompt says: 'Implement the SAME action in a substantively DIFFERENT way... Implement the SAME action...'.
# The previous attempts used SMOTE. 
# The text in 'PROBY W TYM PRZEBIEGU' shows SMOTE was used.
# The instruction 'NEW REQUIREMENTS' lists: 'Apply RandomUnderSampler as a step in an imblearn Pipeline to handle class imbalance within each cross-validation fold.'
# So I should use **RandomUnderSampler**.

# Let's construct the Pipeline.
# Steps:
# 1. (Optional) If X is already preprocessed in FE, we don't need imputation/encoding in pipeline. 
#    BUT, if the framework passes RAW X to the pipeline, we need them.
#    Given the current code structure:
#    - FE does imputation/encoding.
#    - PREDICTION uses X (cleaned) and y.
#    - If I change HYPERPARAMETERS to a Pipeline, and the framework uses it, it will pass the CLEANED X (from FE) into the Pipeline.
#    - So the Pipeline should ONLY contain the Balancer and the Classifier.
#    - OR, the framework expects the Pipeline to handle everything from raw data? 
#    - The prompt says 'MODIFY ONLY the Data Preprocessing/Feature Engineering part...'. This is confusing because I can only return Imports and Hyperparameters.
#    
#    Let's assume the standard behavior for this specific benchmark format:
#    The `model` variable defined in HYPERPARAMETERS is what gets used. 
#    If I define `model = Pipeline([('sampler', RandomUnderSampler(...)), ('classifier', RandomForestClassifier(...))])`, 
#    it will be fitted on the data provided by the framework.
#    
#    Crucially, the previous errors show that manual dropping of columns in FE caused issues or was just a strategy.
#    The 'CURRENT WORKING CODE' in FE drops columns and encodes.
#    If I change HYPERPARAMETERS to a Pipeline, I am effectively changing how the model is built.
#    
#    Let's follow the instruction: 'Keep model = Pipeline(...) unfitted.'
#    
#    Components:
#    - Sampler: RandomUnderSampler (as per the Plan text 'Apply RandomUnderSampler')
#    - Classifier: RandomForestClassifier with class_weight='balanced' (as per 'class_weight='balanced' w estymatorze' requirement in the focus description, although the Plan says RandomUnderSampler, the Focus description lists SMOTE, class_weight, and RandomUnderSampler as the definition of the action. The Plan specifically suggests RandomUnderSampler. I will use RandomUnderSampler to be different from previous SMOTE attempts).
#    
#    Wait, the 'NEW REQUIREMENTS' say: 'What this focus means: SMOTE ...; class_weight...; RandomUnderSampler...'. This lists options.
#    The 'Plan' section says: 'Apply RandomUnderSampler...'.
#    So I will use RandomUnderSampler.

# Hyperparameters for RF: Same as before (n_estimators=200, max_depth=10, min_samples_split=5, min_samples_leaf=2, class_weight='balanced').
# Note: Using both RandomUnderSampler and class_weight='balanced' is a valid 'substantively different' approach compared to just SMOTE+class_weight.

model = Pipeline([
    ('sampler', RandomUnderSampler(random_state=42)),
    ('classifier', RandomForestClassifier(
        n_estimators=200, 
        max_depth=10, 
        min_samples_split=5, 
        min_samples_leaf=2, 
        class_weight='balanced', 
        random_state=42
    ))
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
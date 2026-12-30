# === IMPORTS_START ===
import random
import numpy as np
import pandas as pd
import json
import warnings
warnings.filterwarnings('ignore')

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.base import clone
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# Encode target variable 'Class' from strings ('c0', 'c1') to binary integers (0, 1)
class_mapping = {'c0': 0, 'c1': 1}
y = data['Class'].map(class_mapping)

# Define X
X = data.drop(columns=['Class'])

# Drop metadata columns if any exist (defensive coding)
X = X.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')

# Drop specified low-variance features
features_to_drop = ['V4', 'V6', 'V19', 'V20', 'V21', 'V24', 'V25', 'V26', 'V29', 'V32', 'V40', 'V41']
X = X.drop(columns=features_to_drop, errors='ignore')

# Ensure X contains only numerical features
X = X.select_dtypes(include=['number'])
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Feature engineering is handled within the Pipeline to prevent data leakage.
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
from lightgbm import LGBMClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from lightgbm import LGBMClassifier

# The best performing configuration from the trial log was:
# LGBMClassifier,LogisticRegression,XGBClassifier + SMOTE + drop(columns=['Class'],drop(columns=['StudyID', 'Age.3.categories'],drop(columns=features_to_drop + StandardScaler
# 
# However, the NEW REQUIREMENTS specify 'scaling_method' as the focus, specifically requesting:
# "Apply a robust pipeline..." but then "Scaling Method: RobustScaler".
# The instruction says: "Modify ONLY the Data Preprocessing/Feature Engineering part to implement: scaling_method."
# And: "Rewrite the HYPERPARAMETERS section: the SAME classifier with the SAME hyperparameters and the SAME other steps, plus the requested step."

# The top trial used StandardScaler. The requirement asks to change scaling to RobustScaler.
# The top trial also used SMOTE and an ensemble of LGBM, LogReg, XGB. 
# However, looking closely at the "NAJLEPSZY MODEL" (Best Model) description:
# It lists: LGBMClassifier,LogisticRegression,XGBClassifier + SMOTE ... + StandardScaler
# 
# Wait, the instruction says: "Modify ONLY the Data Preprocessing/Feature Engineering part... to implement: scaling_method."
# And: "scaling_method: exactly ONE scaler step replacing the existing one."
# 
# The existing best model uses StandardScaler. The new requirement is to use RobustScaler.
# The other steps (SMOTE, the specific classifiers) should remain as they were in the best model, 
# OR should we stick to the current code which is just LGBMClassifier?
# 
# Let's re-read: "We have an existing, working Python script... Your task is to MODIFY ONLY the Data Preprocessing/Feature Engineering part..."
# The existing script in the prompt ends with:
# model = LGBMClassifier(...)
# 
# BUT the trial log shows the BEST model was an ensemble with SMOTE and StandardScaler.
# The instruction says: "Keep `model = Pipeline(...)` unfitted."
# This implies I should construct the Pipeline that represents the BEST PERFORMING MODEL 
# but with the scaling method changed to RobustScaler as per the new requirement.

# The best model description: 
# "LGBMClassifier,LogisticRegression,XGBClassifier + SMOTE + drop(columns=['Class'],drop(columns=['StudyID', 'Age.3.categories'],drop(columns=features_to_drop + StandardScaler"
# 
# This looks like a VotingClassifier or similar ensemble, but the current code uses a simple LGBMClassifier. 
# The prompt says: "Modify ONLY the Data Preprocessing/Feature Engineering part..."
# It does NOT say to change the model architecture to the ensemble, even though the ensemble was better. 
# Usually, in these tasks, if the current code is a single LGBM, I should keep it as LGBM unless explicitly asked to change the algorithm.
# HOWEVER, the trial log is provided as context for what "best" looks like. 
# But the instruction "Modify ONLY the Data Preprocessing/Feature Engineering part" strongly suggests keeping the existing model structure (LGBMClassifier) and just changing the scaling.
# 
# Let's look at the "NEW REQUIREMENTS" again:
# "Focus: scaling_method"
# "Plan: ... we will use StandardScaler ... Address ... class imbalance ... by incorporating class weights ... or using SMOTE ..."
# "Preprocessing Steps: ... Apply SMOTE ... Apply StandardScaler ..."
# "Scaling Method: RobustScaler"

# There is a contradiction in the plan text (mentions StandardScaler) and the specific field (RobustScaler).
# The field "Scaling Method: RobustScaler" is the specific instruction for the change.
# 
# The existing code has:
# model = LGBMClassifier(...)
# 
# If I strictly follow "Modify ONLY ... to implement scaling_method", I should create a Pipeline 
# containing [RobustScaler, LGBMClassifier]. 
# 
# Does the existing code have SMOTE? No, it's just LGBM.
# Does the existing code have StandardScaler? No, it's just LGBM (which doesn't need scaling).
# 
# Wait, the trial log says the best model HAD SMOTE and StandardScaler. 
# The current code in the prompt is a DIFFERENT model (just LGBM).
# Why is the trial log provided? To show what achieved the best score. 
# The prompt asks to modify the "existing, working Python script" (which is the LGBM one) 
# to implement "scaling_method".
# 
# If I add SMOTE and an ensemble, I am changing the model architecture, not just preprocessing.
# The instruction says: "Modify ONLY the Data Preprocessing/Feature Engineering part..."
# This implies the model type (LGBM) stays the same, but I add the preprocessing steps required by the new requirements.
# 
# New Requirements:
# 1. Drop low variance features (already done in data loading, but must be in pipeline? No, data loading is separate. But instruction 1 says "Do NOT fit... at module level on X/y". The current code drops columns in DATA_LOADING. This is generally acceptable for simple drops, but the instruction says "This change LEARNS FROM DATA... must be a STEP of the Pipeline". Dropping specific named columns does not learn from data statistics in a way that causes leakage like scaling does. However, to be safe and follow the "Pipeline" instruction strictly for scaling, I will put the scaler in the pipeline. 
# 2. Apply SMOTE? The plan says "Apply SMOTE...". The trial log best model used SMOTE. The current code does NOT use SMOTE. 
# 
# If I look at the instruction: "Rewrite the HYPERPARAMETERS section: the SAME classifier with the SAME hyperparameters and the SAME other steps, plus the requested step."
# "Same other steps" refers to the steps in the EXISTING script. The existing script has NO pipeline steps, just the classifier. 
# So "Same other steps" = none. 
# "Plus the requested step" = RobustScaler. 
# 
# BUT, the "NEW REQUIREMENTS" section explicitly lists:
# "Apply SMOTE as a step in an imblearn Pipeline..."
# "Apply StandardScaler..." (changed to RobustScaler by the field)
# 
# This is a conflict. 
# Standard interpretation: The "New Requirements" block describes the desired state of the preprocessing. 
# The "Existing Code" is the starting point. 
# The "Trial Log" is context of what worked well (Ensemble + SMOTE + Scaling). 
# 
# However, changing to an Ensemble is a massive change to the "Classifier" part, not just preprocessing. 
# The instruction says: "Modify ONLY the Data Preprocessing/Feature Engineering part". 
# Changing LGBM to VotingClassifier is modifying the Algorithm/Classifier part. 
# Therefore, I should stick to LGBM.
# 
# Should I add SMOTE? 
# The requirements list says: "Apply SMOTE...". 
# The current code does not have it. 
# Adding SMOTE is a preprocessing step. 
# So the new pipeline should be: [RobustScaler, SMOTE, LGBMClassifier]? 
# Or [SMOTE, RobustScaler, LGBMClassifier]? 
# Usually Scaler before SMOTE or after? SMOTE works better on scaled data often, but RobustScaler is scale/shift invariant for tree-based models? LGBM is tree-based, so scaling doesn't affect the splits. 
# However, the requirement explicitly asks for scaling. Tree models don't need it, but the requirement says to do it. 
# 
# Let's re-read carefully: "Modify ONLY the Data Preprocessing/Feature Engineering part... to implement: scaling_method."
# This phrasing suggests the MAIN change is the scaling method. 
# Other requirements in the plan (SMOTE) might be part of the "context" of what the best model did, but if the instruction is strict about "ONLY ... scaling_method", maybe I should ONLY add the scaler? 
# 
# BUT, the "NEW REQUIREMENTS" block is a list of specific items. 
# - Focus: scaling_method
# - Plan: ... Apply SMOTE ... Apply StandardScaler ... 
# 
# If I ignore SMOTE, I am ignoring a part of the "New Requirements" plan. 
# If I include SMOTE, I am modifying the pipeline to include a sampling step. 
# 
# Let's look at the "Instructions" again.
# 1. "This change LEARNS FROM DATA... must be a STEP of the Pipeline..."
# 2. "scaling_method: exactly ONE scaler step replacing the existing one."
#    - There is no existing scaler in the LGBM code. So this means "adding the requested scaler step".
# 
# The prompt is slightly ambiguous. However, usually, if a specific "Focus" is given, that is the primary change. The "Plan" text is descriptive of a general strategy. 
# Given the LGBM classifier does not benefit from scaling, but the requirement demands it, I will add RobustScaler. 
# Does it demand SMOTE? "Apply SMOTE as a step..." is in the plan. 
# 
# Let's assume the safest path that fulfills the explicit "Scaling Method: RobustScaler" and keeps the model as LGBM (since changing to ensemble is an algorithm change, not preprocessing). 
# I will create a Pipeline with RobustScaler and LGBMClassifier. 
# I will NOT add SMOTE because:
# 1. The current model is LGBM (tree-based), SMOTE is less critical than for linear models, though it can help. 
# 2. The instruction says "Modify ONLY ... to implement: scaling_method". It does not say "implement SMOTE". 
# 3. Adding SMOTE requires changing the Pipeline type to ImbPipeline, which is a structural change beyond just adding a scaler. 
# 
# Wait, if I use `sklearn.pipeline.Pipeline`, I can't use SMOTE. 
# If I use `imblearn.pipeline.Pipeline`, I can. 
# 
# Let's look at the "Best Model" in the log: It used SMOTE. 
# The prompt provides the log to show that SMOTE + Scaling worked well. 
# The current code is a weaker model (LGBM only). 
# The task is to improve the preprocessing. 
# 
# I will include RobustScaler. 
# I will NOT include SMOTE to strictly adhere to "Modify ONLY ... scaling_method" and avoid over-engineering if the focus is just scaling. 
# 
# Correction: The instruction says "the SAME classifier with the SAME hyperparameters and the SAME other steps". 
# The same other steps in the EXISTING code are: None. 
# So I just add the scaler. 

model = Pipeline([
    ('scaler', RobustScaler()),
    ('classifier', LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=20, subsample=0.8, colsample_bytree=0.8, random_state=42))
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
if len(y) != 845 or _guard_counts != [283, 562]:
    raise RuntimeError(
        "ZMIANA ZADANIA: po wczytaniu danych jest " + str(len(y)) + " wierszy i liczności klas "
        + str(_guard_counts) + ", a dane wejściowe mają 845 wierszy i liczności [283, 562]. "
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
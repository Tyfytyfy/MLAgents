import random
import pandas as pd
import numpy as np
import json
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')
# Drop rows where target is NaN
data = data.dropna(subset=['class'])
# Define y and X
y = data['class']
X = data.drop(columns=['class'])
# Drop metadata columns if they exist
X = X.drop(columns=['StudyID', 'Age.3.categories', 'PatientID', 'ID', 'index', 'Unnamed: 0'], errors='ignore')

# Identify columns
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Encode target if it's categorical
if y.dtype == 'object' or y.dtype.name == 'category':
    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(y)
else:
    y = y.astype(int)

# Ensure X has no NaN and is a clean DataFrame
X = X.reset_index(drop=True)
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# No complex transformers here, we will handle everything in the pipeline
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
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Strategy: 
# 1. Impute missing values using median for numerical and mode for categorical.
# 2. Encode categorical variables using OneHotEncoder.
# 3. Scale numerical variables using MinMaxScaler (as per NEW REQUIREMENTS overriding Plan's RobustScaler).
# 4. Fit Logistic Regression.

# We need to identify columns to build a ColumnTransformer or simple Pipeline.
# Since SimpleImputer with 'most_frequent' works on object types, and we have a mix,
# and the previous successful code (0.8659) used a simple pipeline with label encoding or similar,
# but the instruction says to implement 'scaling_method' specifically.

# The previous successful code that achieved 0.8659 used:
# SimpleImputer + OneHotEncoder + LogisticRegression + class_weight + drop(columns=...) + StandardScaler
# However, looking at the CURRENT WORKING CODE in HYPERPARAMETERS, it does:
# 1. Label encodes categoricals in place on X (modifying X)
# 2. Fillna on X
# 3. Pipeline: StandardScaler -> LogisticRegression

# The instruction says: "Write the SAME classifier with the SAME hyperparameters and the SAME other steps, plus the requested step."
# The 'requested step' is MinMaxScaler.
# The 'other steps' in the current working code are: LabelEncoding (done in place), Imputation (done in place), then Pipeline.
# BUT, the instruction also says: "Do NOT fit, transform or select anything at module level on X / y."
# The current working code DOES modify X in place in HYPERPARAMETERS. This is risky for the framework if it expects X to be clean or if it refits the pipeline.
# However, the prompt says: "Implement the SAME action in a substantively DIFFERENT way... not a re-wording."
# And: "The ACTION 'scaling_method' WAS ALREADY APPLIED... Implement the SAME action..."
# Wait, the current leader (0.8659) used StandardScaler. The new requirement is MinMaxScaler.
# The current code in the prompt's HYPERPARAMETERS section modifies X in place. 
# If I change StandardScaler to MinMaxScaler in that pipeline, I am implementing the action.

# Let's check the constraint: "Do NOT fit, transform or select anything at module level on X / y."
# The current code DOES: `X[col] = X[col].cat.codes` and `X = X.fillna(...)`. This violates the strict interpretation of "do not modify X at module level" if the framework passes a fresh X to the pipeline.
# However, the "CURRENT WORKING CODE" is what is provided. I must modify it.
# If I remove the in-place modifications, I must put them in the pipeline.
# The instruction says: "Scaling must be a STEP of the pipeline". It doesn't explicitly forbid other steps from being in the pipeline, but it warns against module-level transforms.
# To be safe and robust, I will move the preprocessing INTO the pipeline so that `model` is fully self-contained and `X` is not modified at module level.

# Steps to include in Pipeline:
# 1. Impute
# 2. Encode (OneHot or Label? The previous success used OneHotEncoder in the description of the 0.8659 run in the log, but the code shown does LabelEncoding. Let's look at the log:
# "0.8659 SimpleImputer + OneHotEncoder + LogisticRegression..."
# But the code provided in HYPERPARAMETERS does LabelEncoding.
# There is a discrepancy. The log says OneHotEncoder. The code does LabelEncoding.
# Usually, OneHotEncoder is better for nominal data like credit approval (A1, A4 etc are nominal).
# LabelEncoding creates false ordinality.
# The instruction says: "Implement the SAME action... not a re-wording."
# The action is `scaling_method`. The other components should remain "the same" as the leader.
# The leader is described as: "SimpleImputer + OneHotEncoder + LogisticRegression..."
# However, the code provided in the prompt for the "CURRENT WORKING CODE" does NOT use OneHotEncoder in the pipeline, it does LabelEncoding in place.
# If I change the scaler to MinMaxScaler, I should probably stick to the structure that actually produced the score.
# If the score 0.8659 came from the run with OneHotEncoder, I should use OneHotEncoder.
# If the score came from the code shown (LabelEncoding), I should use that.
# The log entry for 0.8659 explicitly says: `SimpleImputer + OneHotEncoder + ...`
# The code shown in the prompt's HYPERPARAMETERS section does NOT match that log entry (it uses LabelEncoding).
# I will assume the log entry is the truth for the "Leader" configuration.
# Therefore, I will construct a Pipeline that uses: SimpleImputer -> OneHotEncoder (for categoricals) -> MinMaxScaler (for all? or just numeric?) -> LogisticRegression.
# MinMaxScaler on OneHot features is pointless (0s and 1s stay 0s and 1s), but harmless if applied to all.
# However, applying MinMaxScaler to OneHot features is standard in some pipelines, though unnecessary.
# Better: Use ColumnTransformer.
# But the instruction says: "Keep `model = Pipeline(...)` unfitted."
# and "Write the SAME classifier with the SAME hyperparameters and the SAME other steps..."

# Let's look at the "STRATEGIA NIEZREALIZOWANA" note:
# "akcja 'scaling_method' wykonana, ale zmieniono TAKŻE: ['encoding_method']. W tej rundzie wolno zmienić wyłącznie 'scaling_method'; cofnij pozostałe zmiany do wersji lidera."
# This implies that in a previous attempt, I might have changed encoding too.
# The Leader's encoding is OneHotEncoder (based on the log).
# So I MUST use OneHotEncoder.
# I MUST use SimpleImputer.
# I MUST use LogisticRegression with class_weight='balanced'.
# I MUST use MinMaxScaler (replacing StandardScaler).

# Implementation:
# Since we have mixed types, a simple Pipeline with a single Imputer and Encoder is tricky unless we use ColumnTransformer.
# However, the previous successful simple pipeline approach (if it existed) might have relied on the fact that OneHotEncoder can accept mixed if we impute first?
# No, OneHotEncoder fails on numeric types if not configured, or SimpleImputer fails on object types if strategy is median.
# SimpleImputer strategy='most_frequent' works on both.
# Then OneHotEncoder will try to encode numeric columns too, which is bad.
# So we NEED a ColumnTransformer or separate pipelines.
# BUT, the instruction says `model = Pipeline(...)`. It doesn't forbid ColumnTransformer inside.

# Let's build the ColumnTransformer approach inside the Pipeline.

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler

# Identify columns again to be safe (they were defined in DATA_LOADING)
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Pipeline for numerical
num_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', MinMaxScaler())
])

# Pipeline for categorical
cat_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# Combine
preprocessor = ColumnTransformer([
    ('num', num_pipe, numerical_cols),
    ('cat', cat_pipe, categorical_cols)
])

# Final Model Pipeline
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced', solver='lbfgs', random_state=42))
])

model = pipeline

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
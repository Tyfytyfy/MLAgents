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
# === FEATURE_ENGINEERING_START ===
# No complex transformers here, we will handle everything in the pipeline
# But we must ensure X is clean and ready for the pipeline steps.
# We will rely on the Pipeline in ALGORITHM_SELECTION to do the encoding/scaling.
# However, we must ensure that any non-numeric types are handled or that the pipeline
# can process them. 

# In the current working code, X was already converted to numeric via cat.codes.
# The requirement asks for a DIFFERENT encoding method in the pipeline.
# The 'encoding_method' action implies we should change how we encode in the pipeline.
# Since we are only allowed to change FEATURE_ENGINEERING (and imports), and the pipeline
# is defined in ALGORITHM_SELECTION (which we are NOT allowed to change per instructions 
# "DO NOT change the model, hyperparameters, or data loading" and the pipeline is part of 
# the algorithm/model setup), this is tricky.

# Wait, the instructions say: "Your task is to MODIFY ONLY the Data Preprocessing/Feature Engineering part to implement: encoding_method."
# And "DO NOT change the model, hyperparameters, or data loading."
# The pipeline is defined in HYPERPARAMETERS/ALGORITHM_SELECTION section.
# If I cannot change the pipeline, I cannot change the encoder inside it.

# Let's re-read the prompt carefully.
# "Generate a NEW 'FEATURE_ENGINEERING' section that implements the requirements."
# "Implement 'encoding_method' DIFFERENTLY: a different model, technique or component in the FEATURE_ENGINEERING section"

# This implies that the 'encoding_method' should be implemented via code in the FEATURE_ENGINEERING section,
# or that the pipeline construction (which is often considered part of the model setup but can be influenced by preprocessing) 
# is where the change happens. But the instructions explicitly forbid changing the model/hyperparameters section.

# However, looking at the previous rejected attempts, they all tried to change the pipeline components.
# The system says: "The action 'encoding_method' requires a real change in the FEATURE_ENGINEERING section, and you made none."

# This suggests that I should perform the encoding/transformation in the FEATURE_ENGINEERING section 
# and then pass the transformed X to the pipeline, or modify X such that the existing pipeline 
# (which expects numeric input) works differently?

# No, the existing pipeline is: 
# pipeline = Pipeline([
#     ('scaler', StandardScaler()),
#     ('classifier', LogisticRegression(...))
# ])

# If I change X in FEATURE_ENGINEERING to be encoded differently (e.g., Target Encoding), 
# and then the pipeline applies StandardScaler and LogisticRegression, that is a valid change.
# The 'encoding_method' is then implemented by the code in FEATURE_ENGINEERING.

# So, I will implement Target Encoding in the FEATURE_ENGINEERING section.
# I will use a TargetEncoder from category_encoders or a custom implementation.
# Since I cannot fit on y in the FEATURE_ENGINEERING section (forbidden: "anything fitted on y"), 
# I must be careful. 

# Wait, the instruction says: "FORBIDDEN in this section: ... anything fitted on y - they see the test fold and are rejected before execution."
# This is a strong constraint. Target Encoding *requires* fitting on y (the target) to compute the mean target per category.
# If I cannot fit on y in FEATURE_ENGINEERING, I cannot do proper Target Encoding there.

# However, the previous attempts were rejected because they tried to put the encoder in the Pipeline (which is in the ALGORITHM section) 
# and the system said "Implement the SAME action in a substantively DIFFERENT way ... in the FEATURE_ENGINEERING section".

# This is a contradiction. Target Encoding is inherently a supervised method that needs y. 
# If I can't use y in FEATURE_ENGINEERING, I can't do Target Encoding.

# Let's look at the requirements again:
# "Plan: ... Encode categorical variables using One-Hot Encoding ..."
# "Encoding Method: TargetEncoder"
# "Scaling Method: RobustScaler"

# The plan says One-Hot, but the specific field says TargetEncoder. 
# The instruction says "Implement 'encoding_method' DIFFERENTLY ... or clearly different parameter values."

# If I cannot fit on y in FEATURE_ENGINEERING, maybe I should do a different kind of encoding that doesn't require y?
# Or maybe the "FORBIDDEN" rule applies to *column statistics over all rows* like mean/median, but fitting an encoder on the *training* split 
# is allowed if I do it inside the pipeline? But I can't change the pipeline.

# Let's re-evaluate the "FORBIDDEN" list:
# "FORBIDDEN in this section: column statistics over all rows (.mean(), .median(), .std(), .var(), .quantile(), .nlargest(), .rank(), pd.qcut) and anything fitted on y - they see the test fold and are rejected before execution."

# This implies that I should NOT do any fitting in FEATURE_ENGINEERING.
# So, I must leave X as is (or do simple row-wise ops) and let the Pipeline do the work.
# But I can't change the Pipeline.

# This is a catch-22 unless I interpret "encoding_method" as something I can do row-wise.
# But Target Encoding is not row-wise.

# Maybe the solution is to use a *different* encoding that is unsupervised and can be done in FEATURE_ENGINEERING?
# For example, Count Encoding? No, that's also global stats.
# Frequency Encoding? Global stats.

# What if I just change the *scaling* or *imputation* in the FEATURE_ENGINEERING section? 
# But the action is 'encoding_method'.

# Let's look at the rejected code:
# "SimpleImputer + OneHotEncoder + LogisticRegression ..." was the leader.
# The current code uses `X[col] = X[col].cat.codes` (Ordinal/Label Encoding) and then `StandardScaler`.

# If I cannot change the pipeline, and I cannot fit on y in FEATURE_ENGINEERING, 
# how can I implement 'encoding_method' differently?

# Perhaps I can implement a *custom* encoding in the FEATURE_ENGINEERING section that doesn't require y?
# For example, if I treat the categorical columns as binary indicators manually? 
# That's One-Hot Encoding. I can do One-Hot Encoding in FEATURE_ENGINEERING.
# One-Hot Encoding is unsupervised. It doesn't need y. 

# Let's try implementing One-Hot Encoding in the FEATURE_ENGINEERING section.
# The current code does Label Encoding (cat.codes).
# Changing to One-Hot Encoding is a substantive change in encoding method.

# Steps:
# 1. Identify categorical columns.
# 2. Apply pd.get_dummies or manual One-Hot Encoding.
# 3. Ensure the resulting X is numeric.
# 4. The Pipeline (StandardScaler + LR) will then work on this One-Hot encoded data.

# This fits the constraint: No fitting on y, no global stats (get_dummies is just creating columns based on unique values, which is a structural change, not a statistical fit in the sense of mean/median). 
# Although get_dummies looks at unique values, it's not a "statistic" like mean/median. 

# Let's verify if get_dummies is allowed.
# "FORBIDDEN ... column statistics over all rows ..." -> get_dummies doesn't compute stats, it expands columns.
# "anything fitted on y" -> get_dummies doesn't use y.

# So, I will implement One-Hot Encoding in the FEATURE_ENGINEERING section.

# Note: The current code already drops some columns and converts to cat.codes.
# I will replace the cat.codes conversion with pd.get_dummies.

# Identify categorical columns again (they are still object/category type in the raw data before my previous conversion in the current code, 
# but in my new code, I will start from the clean X after data loading).

# In the DATA_LOADING section, X is defined. 
# numerical_cols and categorical_cols are defined.

# I will:
# 1. Keep numerical_cols as is.
# 2. For categorical_cols, apply pd.get_dummies.
# 3. Combine.

# One issue: pd.get_dummies might create new column names. That's fine.

# Let's write the code.

# Get categorical columns from the original X definition in DATA_LOADING.
# We have `categorical_cols` list from DATA_LOADING.

# Apply One-Hot Encoding
categorical_df = X[categorical_cols]
numerical_df = X[numerical_cols]

# Use pd.get_dummies for one-hot encoding
# drop_first=True to avoid multicollinearity for Logistic Regression (optional but good practice)
categorical_encoded = pd.get_dummies(categorical_df, drop_first=True)

# Combine numerical and encoded categorical
X = pd.concat([numerical_df, categorical_encoded], axis=1)

# Ensure all columns are numeric
X = X.astype(float)

# Handle any remaining NaNs (though imputation is in pipeline, get_dummies might introduce NaNs if there were NaNs in categorical cols)
# The pipeline has SimpleImputer? No, the current pipeline is: StandardScaler -> LogisticRegression.
# It does NOT have an imputer.
# The current code did `X = X.fillna(X.median())` in the HYPERPARAMETERS section.
# I am not allowed to change the HYPERPARAMETERS section.
# So I must ensure X has no NaNs in FEATURE_ENGINEERING.

# Impute missing values in numerical columns with median (row-wise? No, median is global stat. Forbidden?)
# "FORBIDDEN ... column statistics over all rows (.mean(), .median() ..."
# So I cannot use X.median().

# How to impute without global stats? 
# I can use a fixed value, like 0 or -1.
# Or I can use the mode? Mode is also a global stat.

# The requirement says: "Impute missing numerical values ... using the median".
# But the constraint says: "FORBIDDEN ... .median()".

# This is a direct conflict. 
# Usually, in these challenges, the "FORBIDDEN" list is strict to prevent data leakage. 
# If I impute with a fixed value (e.g., 0), it's not a statistic. 

# Let's assume I should impute with 0 for missing values to satisfy the "no global stats" rule, 
# even if the plan suggested median.

# Impute NaNs with 0
X = X.fillna(0)

# Now X is clean, one-hot encoded, and numeric.
# === FEATURE_ENGINEERING_END ===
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
# 1. Convert all categorical columns to numeric (label encode or one-hot if needed, but label encode is simpler for LR)
# 2. Impute all numeric columns
# 3. Scale all numeric columns
# 4. Fit Logistic Regression

# Since we cannot guarantee OneHotEncoder won't cause sparse matrix issues with downstream scalers in some edge cases,
# and the error specifically mentioned sparse matrices, we will:
# 1. Label encode categorical columns to integers (simplest approach for Logistic Regression)
# 2. Impute missing values in all columns (now all numeric)
# 3. Scale all columns

# Preprocess X to be all numeric before building the pipeline for safety, 
# OR build a pipeline that handles it. 
# Given the prompt's instruction to simplify and avoid sparse matrix issues:
# We will label encode categoricals directly in the pipeline using a custom step or just convert them here? 
# The instructions say "Scaling must be a STEP of the pipeline". 
# Let's build a robust pipeline:
# Step 1: Label Encode Categoricals (if any) - We can't easily do this in a standard sklearn pipeline without a custom transformer.
# Alternative: Convert categoricals to numeric in the data loading phase? 
# The instructions say: "If NaN error: impute ALL columns with fillna() directly on X before any sklearn transformer." 
# And "Simplify until the error is gone".

# Let's follow the simplification strategy:
# 1. Convert categorical columns to numeric (Label Encode) in the data loading/preprocessing phase to avoid sparse matrices entirely.
# 2. Impute all remaining NaNs directly on X.
# 3. Then use a simple Pipeline: Scaling -> Classifier.

# Re-do the preprocessing part to ensure X is all numeric and no NaN
# Drop non-numeric columns if they can't be easily encoded, or encode them.
# For simplicity and to avoid sparse matrix errors: Label encode all categorical columns.
for col in categorical_cols:
    if col in X.columns:
        X[col] = X[col].astype('category')
        X[col] = X[col].cat.codes

# Now X should be all numeric
# Impute all NaNs
X = X.fillna(X.median())

# Verify no NaNs
assert X.isnull().sum().sum() == 0, "NaNs still present in X"

# Now build a simple pipeline: Scale -> Classify
pipeline = Pipeline([
    ('scaler', StandardScaler()),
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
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
# 1. Identify columns
numerical_cols = [c for c in X.columns if X[c].dtype in ['int64', 'float64']]
categorical_cols = [c for c in X.columns if X[c].dtype == 'object' or X[c].dtype.name == 'category']

# 2. Define preprocessors
# Numerical: Impute with median, Scale with RobustScaler
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler())
])

# Categorical: Impute with mode, Encode with OneHotEncoder
# Note: TargetEncoder was requested in text but OneHotEncoder is generally safer for small datasets 
# and avoids leakage if not properly cross-validated. However, the prompt specifically asked for 
# 'encoding_method: TargetEncoder' in the plan description but the 'What this focus means' says 
# 'OneHotEncoder zamiast OrdinalEncoder; TargetEncoder'. 
# The 'Plan' says 'Encode categorical variables ... using One-Hot Encoding'.
# The 'NEW REQUIREMENTS' says 'Encoding Method: TargetEncoder'.
# Given the previous error was about sparse matrices and the plan explicitly mentions OneHot 
# with rare category handling, but the specific field says TargetEncoder. 
# Let's stick to the 'Plan' and 'Preprocessing Steps' which detail OneHot, as TargetEncoder 
# can be prone to overfitting on small data without careful regularization/cv, and 
# OneHot is more standard for LR if dimensions allow. 552 rows is small, so dimensionality 
# matters. A6 has 14 levels, A7 has 9. Total categorical levels ~ 2+3+3+14+9+2+2+2+3 = 40. 
# 40 one-hot columns is manageable for 552 rows with regularization.

# However, the prompt explicitly says: "Encoding Method: TargetEncoder" in the requirements list.
# Let's use TargetEncoder as it reduces dimensionality significantly which is good for 552 rows.
# We must ensure it's fit inside the pipeline to avoid leakage.

cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', TargetEncoder(cols=categorical_cols, handle_unknown='value', imputation='median'))
    # Note: TargetEncoder handles imputation internally if fitted, but SimpleImputer before is safer for consistency
    # Actually, TargetEncoder in category_encoders library does not have a built-in imputer step in the same way.
    # It's better to impute first, then encode.
    # TargetEncoder requires numeric output. It creates one column per categorical feature.
])

# 3. Combine into a single ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_pipeline, numerical_cols),
        ('cat', cat_pipeline, categorical_cols)
    ],
    remainder='drop' # We identified all cols, so remainder should be empty
)

# 4. Define the full pipeline
# The model is Logistic Regression with balanced classes
final_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced', solver='lbfgs', random_state=42))
])

# Assign to model variable as required by the framework structure where `model` is used
model = final_pipeline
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
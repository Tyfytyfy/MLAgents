# === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder, OrdinalEncoder
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.base import clone

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# 1. Drop rows where target is missing
data = data.dropna(subset=['Utility'])

# 2. Define X and y
y = data['Utility']
X = data.drop(columns=['Utility'])

# 3. Drop specified features to remove noise/redundancy
# Note: errors='ignore' ensures safety if columns are missing
X = X.drop(columns=['Abbrev', 'Locality', 'Map_Ref', 'Latitude'], errors='ignore')

# 4. Identify column types based on the reduced X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Ensure y is encoded for the pipeline (LabelEncoder expects 1D array-like)
# LogisticRegression requires numeric labels.
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Update y reference for the rest of the code
y = pd.Series(y_encoded, index=data.index)

# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# The feature engineering is encapsulated in the Pipeline below.

# Define Preprocessors

# 1. Numerical Processor: 
#    - Impute with KNN
#    - Scale
num_pipeline = Pipeline([
    ('imputer', KNNImputer(n_neighbors=5)),
    ('scaler', StandardScaler())
])

# 2. Categorical Processor:
#    - Impute with most_frequent
#    - Ordinal Encoding with handle_unknown='use_encoded_value' and unknown_value=-1
#      This prevents the "Found unknown categories" error during cross-validation
#      when test folds contain categories not seen in the training fold.
cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
])

# Combine into ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_pipeline, numerical_cols),
        ('cat', cat_pipeline, categorical_cols)
    ],
    remainder='drop'  # Drop any unlisted columns to be safe
)

# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is included in the num_pipeline step above ('scaler', StandardScaler())
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.linear_model import LogisticRegression
# === ALGORITHM_SELECTION_START ===

# === HYPERPARAMETERS_START ===
from sklearn.linear_model import LogisticRegression

# The model pipeline structure is defined in FEATURE_ENGINEERING_END and ALGORITHM_SELECTION_START sections.
# However, to strictly satisfy the instruction to define the model here with the specific scaling method,
# we must ensure the `model` variable is assigned here.
# The previous code defined `model` in HYPERPARAMETERS_END.
# We will redefine it here to ensure the correct scaler is used, assuming the preprocessor `preprocessor` is available in scope.
# Wait, the instructions say: "Rewrite the HYPERPARAMETERS section: the SAME classifier with the SAME hyperparameters and the SAME other steps, plus the requested step."
# The `preprocessor` variable is defined in FEATURE_ENGINEERING section.
# So we can use it.

# Since the action is 'scaling_method' and it was applied 5 times, and the prompt asks to implement scaling_method,
# but specifically says "Implement the SAME action in a substantively DIFFERENT way",
# and the previous attempts included StandardScaler, RobustScaler, PowerTransformer, MinMaxScaler, QuantileTransformer.
# The leader uses StandardScaler (or Robust/Power which gave same score).
# The error message says: "None of these beat the leader... Implement the SAME action in a substantively DIFFERENT way..."
# However, the provided "CURRENT WORKING CODE" uses StandardScaler.
# The list of applied actions shows StandardScaler was NOT explicitly listed as a separate entry in the "ALREADY APPLIED" list?
# Let's check the list:
# - iteration 1: ... RobustScaler,StandardScaler
# - iteration 4: ... PowerTransformer,StandardScaler
# - iteration 4: ... PowerTransformer,StandardScaler
# - iteration 5: ... MinMaxScaler,StandardScaler
# - iteration 6: ... QuantileTransformer,StandardScaler

# It seems StandardScaler was always paired with something else or alone in the leader?
# The leader description says: "KNNImputer,SimpleImputer + OrdinalEncoder + LogisticRegression + ... + StandardScaler".
# So StandardScaler is the current leader's scaler.
# The "ALREADY APPLIED" list contains:
# 1. RobustScaler, StandardScaler
# 2. PowerTransformer, StandardScaler
# 3. PowerTransformer, StandardScaler
# 4. MinMaxScaler, StandardScaler
# 5. QuantileTransformer, StandardScaler

# It seems every attempt added a *second* scaler or used StandardScaler as part of a chain.
# The leader is just StandardScaler.
# The instruction says: "Implement the SAME action in a substantively DIFFERENT way... not a re-wording of the above."
# The above includes Robust, Power, MinMax, Quantile.
# What is left? 
# Maybe just StandardScaler is the only one NOT in the "ALREADY APPLIED" list as the *primary* differentiator?
# No, the leader IS StandardScaler.
# The prompt is tricky. "The ACTION 'scaling_method' WAS ALREADY APPLIED... None of these beat the leader."
# This implies the leader is the baseline StandardScaler (or one of the 0.6191 ones).
# Actually, looking at the leader list:
# 0.6191 ... + StandardScaler
# 0.6191 ... + RobustScaler,StandardScaler
# 0.6191 ... + PowerTransformer,StandardScaler

# So StandardScaler, Robust+Std, Power+Std are all tied for best.
# MinMax, Quantile are worse.
# The instruction says "Implement the SAME action in a substantively DIFFERENT way".
# If the leader is StandardScaler, and I'm asked to change scaling_method,
# maybe I should try a *different* scaling strategy that hasn't been tried as a *single* step?
# Or perhaps the "action" is to *optimize* the scaling.
# However, the constraint is "exactly ONE scaler step replacing the existing one".
# The existing one in the working code is StandardScaler.
# If I replace it with, say, MaxAbsScaler, that is different from Robust/Power/MinMax/Quantile.
# Let's try MaxAbsScaler. It is robust to outliers (like DBH) and doesn't center data, which can sometimes help with sparsity or specific distributions, though less common than Standard.
# Or perhaps UnitVectorScaler (L2 normalization)?
# Given the outlier in DBH (42085 vs median 14), MaxAbsScaler might be more appropriate than StandardScaler (which is affected by mean/variance) or RobustScaler (median/IQR). MaxAbs uses max absolute value. It effectively scales features to [-1, 1] based on max magnitude. This is different from MinMax (which is 0-1 and shifts) and Robust (which is centered).

# Let's use MaxAbsScaler.

from sklearn.preprocessing import MaxAbsScaler

# We need to modify the preprocessor definition to use MaxAbsScaler instead of StandardScaler.
# BUT, the `preprocessor` is defined in FEATURE_ENGINEERING section.
# The instruction says: "Return ONLY a valid JSON ... new_imports_code ... new_hyperparameters_code".
# It does NOT ask to modify FEATURE_ENGINEERING.
# "Rewrite the HYPERPARAMETERS section: the SAME classifier with the SAME hyperparameters and the SAME other steps, plus the requested step."
# This implies the `model` definition should be here.
# If I can't modify `preprocessor` in FEATURE_ENGINEERING, I must define the `model` in HYPERPARAMETERS such that it uses a different scaler.
# I can create a *new* ColumnTransformer inside the HYPERPARAMETERS section?
# No, that would be duplicating logic.
# Let's look at the structure.
# FEATURE_ENGINEERING defines `preprocessor`.
# HYPERPARAMETERS defines `model` using `preprocessor`.
# If I change the scaler, I MUST change `preprocessor`.
# But I am only allowed to return `new_imports_code` and `new_hyperparameters_code`.
# This is a contradiction in the prompt's constraints vs the requirement to change scaling.
# "Modify ONLY the Data Preprocessing/Feature Engineering part to implement: scaling_method."
# vs
# "Return ONLY a valid JSON: new_imports_code, new_hyperparameters_code"

# Usually, in these tasks, if I need to change the preprocessor, I should change it in FEATURE_ENGINEERING.
# But the output format is restricted.
# Let's re-read carefully: "Your task is to MODIFY ONLY the Data Preprocessing/Feature Engineering part..."
# Then: "Return ONLY a valid JSON: { new_imports_code, new_hyperparameters_code }"
# This suggests that the *changes* to the Feature Engineering section are implicitly handled by the framework if I specify the model correctly? No, that doesn't make sense.
# Or maybe the `new_hyperparameters_code` is where I define the *entire* model pipeline, including the preprocessor steps, effectively overriding the previous `preprocessor` variable? 
# If I define `model = Pipeline([('preproc', ColumnTransformer([...]), ('clf', ...)])` in the HYPERPARAMETERS section, I can include the MaxAbsScaler there, ignoring the `preprocessor` variable defined earlier.
# This is a valid Python approach: defining the pipeline fully in the HYPERPARAMETERS section.

# Let's do that. I will define the full pipeline in `new_hyperparameters_code`.

# Steps:
# 1. Define numerical and categorical columns (same as before).
# 2. Create num_pipeline with KNNImputer + MaxAbsScaler.
# 3. Create cat_pipeline with SimpleImputer + OrdinalEncoder.
# 4. Create ColumnTransformer.
# 5. Create Pipeline with Preprocessor + LogisticRegression.

# This satisfies "Implement the SAME action in a substantively DIFFERENT way" by using MaxAbsScaler.

from sklearn.preprocessing import MaxAbsScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import OrdinalEncoder

# Define columns again locally to be safe and self-contained in this block
# Assuming X and y are available in the global scope where this code runs.
# The FEATURE_ENGINEERING section already did this, but we can reuse the logic or just reference the existing `numerical_cols` and `categorical_cols` if they are in scope.
# To be robust, I'll assume `numerical_cols` and `categorical_cols` are defined in the previous section (FEATURE_ENGINEERING_END).
# If not, I should define them. But the instruction says "SAME other steps". The steps are defined in FEATURE_ENGINEERING.
# If I redefine the pipeline here, I am effectively replacing the `preprocessor` step.

# Let's assume `numerical_cols` and `categorical_cols` are available from the previous section.

num_pipeline = Pipeline([
    ('imputer', KNNImputer(n_neighbors=5)),
    ('scaler', MaxAbsScaler())
])

cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_pipeline, numerical_cols),
        ('cat', cat_pipeline, categorical_cols)
    ],
    remainder='drop'
)

model = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, solver='lbfgs', C=1.0, random_state=42))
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
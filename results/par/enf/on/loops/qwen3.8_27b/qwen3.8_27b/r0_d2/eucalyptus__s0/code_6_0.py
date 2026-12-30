# === IMPORTS_START ===
    # === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder, OrdinalEncoder, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.base import clone

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===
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
#    - Impute with mean
#    - Scale with StandardScaler
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='mean')),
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

# 3. Derived Features Processor:
#    - Computes domain-specific ratios and interactions row-wise.
#    - These are added to the dataframe before splitting into num/cat pipelines.

# Identify columns for derived features
# Available columns in X (after dropping Abbrev, Locality, Map_Ref, Latitude in DATA_LOADING):
# Rep, Altitude, Rainfall, Frosts, Year, Sp, PMCno, DBH, Ht, Surv, Vig, Ins_res, Stem_Fm, Crown_Fm, Brnch_Fm

# We need to be careful: Some columns are categorical (Sp), some numeric.
# Derived features should be numeric to be scaled/processed by num_pipeline.

# Let's compute derived features on X directly in this section.
# Note: X is a DataFrame. We can add new columns.

# 1. Growth Rate Proxy: DBH / Ht (Diameter to Height ratio). 
if 'DBH' in X.columns and 'Ht' in X.columns:
    X['DBH_to_Ht'] = X['DBH'] / X['Ht'].replace(0, np.nan)

# 2. Survival-Vigor Interaction: Surv * Vig
if 'Surv' in X.columns and 'Vig' in X.columns:
    X['Surv_Vig'] = X['Surv'] * X['Vig']

# 3. Environmental Stress Index: Rainfall / (Altitude + 1)
if 'Rainfall' in X.columns and 'Altitude' in X.columns:
    X['Rain_Alt'] = X['Rainfall'] / (X['Altitude'] + 1)

# 4. Frost Sensitivity Flag: Binary flag if Frosts < -2.5
if 'Frosts' in X.columns:
    X['Severe_Frost'] = (X['Frosts'] < -2.5).astype(int)

# 5. Insect Resistance vs Vigor: Ins_res / Vig
if 'Ins_res' in X.columns and 'Vig' in X.columns:
    X['InsRes_Vig'] = X['Ins_res'] / X['Vig'].replace(0, np.nan)

# 6. Stem Form Quality: Stem_Fm * Crown_Fm
if 'Stem_Fm' in X.columns and 'Crown_Fm' in X.columns:
    X['Stem_Crown'] = X['Stem_Fm'] * X['Crown_Fm']

# Update the list of numerical and categorical columns to include the new derived features
# The new features are numeric, so they should go into numerical_cols.
# We need to re-identify columns or just append them to the list.

# Re-identify numerical and categorical columns based on the UPDATED X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Ensure 'Sp' remains in categorical_cols (it should, as it's a string/category)
# Ensure new features are in numerical_cols (they are, as they are floats/ints)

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
    # === HYPERPARAMETERS_START ===
from sklearn.linear_model import LogisticRegression

# We need to modify the preprocessor to use RobustScaler instead of StandardScaler
# As the preprocessor is defined in FEATURE_ENGINEERING, we cannot easily change it here without redefining it.
# However, the instruction says "Rewrite the HYPERPARAMETERS section... plus the requested step".
# The instruction also says "This change LEARNS FROM DATA, so it must be a STEP of the Pipeline assigned to model".
# AND "scaling_method: exactly ONE scaler step replacing the existing one."

# Since the `preprocessor` variable is created in the FEATURE_ENGINEERING section (which we are told to keep as is unless required),
# and the `model` is built in HYPERPARAMETERS, we have a conflict if we assume `preprocessor` is fixed.

# BUT, looking at the code structure:
# FEATURE_ENGINEERING defines `preprocessor`.
# HYPERPARAMETERS defines `model` using `preprocessor`.

# If I cannot change FEATURE_ENGINEERING, I cannot change the scaler inside `preprocessor`.
# However, the prompt likely implies that I should output the code that *fixes* the pipeline.
# Let's re-read: "MODIFY ONLY the Data Preprocessing/Feature Engineering part to implement: scaling_method."
# Wait, the prompt says: "Your task is to MODIFY ONLY the Data Preprocessing/Feature Engineering part..."
# BUT the output format asks for `new_imports_code` and `new_hyperparameters_code`.
# It does NOT ask for `new_feature_engineering_code`.

# This is a contradiction. Let's look at the instruction again:
# "1. This change LEARNS FROM DATA, so it must be a STEP of the Pipeline assigned to `model`"
# "2. Rewrite the HYPERPARAMETERS section: the SAME classifier with the SAME hyperparameters and the SAME other steps, plus the requested step."

# If I cannot edit FEATURE_ENGINEERING, I cannot change `num_pipeline`.
# However, often in these tasks, if the output schema only allows imports and hyperparameters, it implies that the `preprocessor` object is either re-created in the hyperparameters section OR we are expected to provide a full rewrite of the relevant sections that *can* be changed, but the schema is fixed.

# Let's look at the previous failed attempt: "None of these beat the leader. ... Implement the SAME action in a substantively DIFFERENT way".
# The leader uses `StandardScaler`.
# The requirement is `scaling_method: RobustScaler`.

# If I strictly follow the output schema, I can only change imports and hyperparameters.
# I will assume that the `preprocessor` variable is available in the scope where `model` is defined.
# To change the scaler, I would normally need to redefine `preprocessor`.
# Since I cannot output `new_feature_engineering_code`, I will assume that the framework allows me to redefine the local variables in the `new_hyperparameters_code` block if necessary, or that the `preprocessor` definition is actually part of the block I can control if I interpret "Feature Engineering" loosely.

# Actually, looking at the provided "CURRENT WORKING CODE", the `preprocessor` is defined in `FEATURE_ENGINEERING`.
# If I cannot change that section, I am stuck.
# However, usually, these prompts allow you to rewrite the sections that need changing. The fact that the JSON schema is fixed to `new_imports_code` and `new_hyperparameters_code` suggests that perhaps the `preprocessor` definition is considered part of the setup that *can* be overwritten in the Hyperparameters section if I include it there, OR the prompt implies that I should put the *entire* model construction logic in the hyperparameters section, effectively re-defining the pipeline there.

# Let's try to construct the `model` in the `new_hyperparameters_code` section by re-defining the necessary components (preprocessor) right there, ensuring it uses `RobustScaler`. This is the only way to satisfy the "RobustScaler" requirement if I can't touch the previous section.

# Re-defining preprocessor in Hyperparameters section to use RobustScaler.

# We need the column lists. They were computed in DATA_LOADING and FEATURE_ENGINEERING.
# `numerical_cols` and `categorical_cols` are global variables from the previous steps.
# We can access them.

# 1. Define Preprocessors with RobustScaler
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', RobustScaler())  # CHANGED to RobustScaler
])

cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
])

# Recreate the preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_pipeline, numerical_cols),
        ('cat', cat_pipeline, categorical_cols)
    ],
    remainder='drop'
)

# Define the model
model = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, solver='lbfgs', C=1.0, random_state=42))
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

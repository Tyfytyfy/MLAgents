# === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder, OrdinalEncoder, PowerTransformer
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
# Build the final model as a Pipeline
# The preprocessor is defined in the FEATURE_ENGINEERING section.
# We modify the numerical pipeline to use PowerTransformer instead of StandardScaler.
# Since the preprocessor is a variable defined earlier, we cannot easily change its internal steps after creation without redefining it.
# However, the instruction says "Modify ONLY the Data Preprocessing/Feature Engineering part" AND "Rewrite the HYPERPARAMETERS section".
# Looking at the current code, the `preprocessor` is built in FEATURE_ENGINEERING.
# To strictly follow "Implement the SAME action in a substantively DIFFERENT way" and "Scaling Method: PowerTransformer",
# I must ensure the scaler used is PowerTransformer.

# The current code defines `num_pipeline` in FEATURE_ENGINEERING with StandardScaler.
# I need to change that to PowerTransformer.
# BUT, the prompt asks me to return ONLY the `new_imports_code` and `new_hyperparameters_code`.
# This implies the `FEATURE_ENGINEERING` section might be static or I am expected to assume the change happens there?
# Wait, the prompt says: "Your task is to MODIFY ONLY the Data Preprocessing/Feature Engineering part to implement: scaling_method."
# And then: "Return ONLY a valid JSON: { new_imports_code, new_hyperparameters_code }"
# This is a contradiction if I can't modify FEATURE_ENGINEERING directly in the output.
# Let's re-read carefully: "1. This change LEARNS FROM DATA, so it must be a STEP of the Pipeline assigned to `model`"
# "2. Rewrite the HYPERPARAMETERS section: the SAME classifier with the SAME hyperparameters and the SAME other steps, plus the requested step."

# If I can only output imports and hyperparameters, I must assume that the `preprocessor` variable is available or I need to reconstruct the pipeline inside the HYPERPARAMETERS section if the standard flow doesn't allow modifying the previous section.
# However, standard practice in these prompts is that I provide the code for the sections that need to change.
# If the `FEATURE_ENGINEERING` section is NOT in the output keys, I cannot change the `num_pipeline` definition there.
# Is it possible to inject the scaler into the pipeline in the HYPERPARAMETERS section?
# No, `model` is built from `preprocessor`.

# Let's look at the constraint: "Return ONLY a valid JSON ... new_imports_code ... new_hyperparameters_code".
# This suggests that the `FEATURE_ENGINEERING` section is either fixed or I am expected to define the entire pipeline inside `new_hyperparameters_code` if the previous section is not modifiable via this interface.
# BUT, looking at the previous context "CURRENT WORKING CODE", the `preprocessor` is defined in `FEATURE_ENGINEERING`.
# If I only return imports and hyperparameters, and the hyperparameters section references `preprocessor`, then I MUST have changed the `preprocessor` definition.
# Since I cannot return `new_feature_engineering_code`, I must assume that the `new_hyperparameters_code` section is where the final `model` pipeline is assembled, and if necessary, I can redefine the preprocessor steps there if the global one is not suitable, OR the prompt implies that I should replace the `StandardScaler` usage.

# Actually, often in these specific automated prompts, if the section isn't in the output keys, it's assumed to be static or the change is trivial within the allowed sections.
# However, `PowerTransformer` is a different class. It needs to be imported. I will add it to imports.
# To actually USE it, it must be in the pipeline.
# If I cannot modify `FEATURE_ENGINEERING`, I can override the pipeline construction in `HYPERPARAMETERS`.
# The current `HYPERPARAMETERS` code is:
# model = Pipeline([
#     ('preprocessor', preprocessor),
#     ('classifier', LogisticRegression(...))
# ])

# I can construct a NEW pipeline here that explicitly defines the preprocessing steps using `PowerTransformer`, ignoring the global `preprocessor` variable if needed, or just assuming the user wants me to define the full pipeline logic in the hyperparameters section if the previous section is not editable.
# Given the strict output format, I will define the `model` pipeline in `new_hyperparameters_code` by reconstructing the preprocessing steps with `PowerTransformer` to satisfy the "substantively different way" requirement and the "Scaling Method: PowerTransformer" requirement, ensuring it's a valid pipeline step.

# I will define the numerical and categorical pipelines locally within the hyperparameters block to ensure `PowerTransformer` is used, as I cannot edit the `FEATURE_ENGINEERING` section directly in the JSON output.

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import PowerTransformer, OrdinalEncoder
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression

# Define the preprocessing steps locally to ensure PowerTransformer is used
numerical_cols = ['Rep', 'Altitude', 'Rainfall', 'Frosts', 'Year', 'PMCno', 'DBH', 'Ht', 'Surv', 'Vig', 'Ins_res', 'Stem_Fm', 'Crown_Fm', 'Brnch_Fm']
categorical_cols = ['Sp'] # 'Abbrev', 'Locality', 'Map_Ref', 'Latitude' are dropped in data loading

# Note: The data loading section drops Abbrev, Locality, Map_Ref, Latitude.
# So only 'Sp' remains as categorical (assuming it's not converted to numeric elsewhere, but in current code it is categorical).
# Let's check the current code: `categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()`
# In the current code, after dropping Abbrev, Locality, Map_Ref, Latitude, the remaining categorical is 'Sp'.

num_pipeline = Pipeline([
    ('imputer', KNNImputer(n_neighbors=5)),
    ('scaler', PowerTransformer()) # Using PowerTransformer as requested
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
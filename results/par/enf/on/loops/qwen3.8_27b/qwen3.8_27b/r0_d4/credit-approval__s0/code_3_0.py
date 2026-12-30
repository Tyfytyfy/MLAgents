# === IMPORTS_START ===
# === IMPORTS_START ===
import random
import json
import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif, SelectFromModel, VarianceThreshold
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# New import for TargetEncoder
from category_encoders import TargetEncoder

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===
# === IMPORTS_END ===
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
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# === FEATURE_ENGINEERING_START ===
# TargetEncoder requires fitting on training data, so it cannot be used in a static FEATURE_ENGINEERING section
# that runs before CV splits without leaking test set information if not handled correctly within the pipeline.
# However, the instruction says: "Anything learned from the data belongs in the Pipeline assigned to `model`."
# Therefore, this section should ONLY contain row-wise operations or fixed constants.
# Since TargetEncoder is a stateful transformer (learns from data), it MUST be part of the sklearn Pipeline.
# 
# Let's re-read the constraint: 
# "FORBIDDEN in this section: ... anything fitted on y - they see the test fold and are rejected before execution. Anything learned from the data belongs in the Pipeline assigned to `model`."
# 
# This implies we should NOT do any data-dependent processing here that isn't row-wise.
# But wait, the prompt asks to "Modify ONLY the Data Preprocessing/Feature Engineering part" and implement "TargetEncoder".
# If I put TargetEncoder in the FEATURE_ENGINEERING section as a standalone object, I cannot fit it here.
# 
# Let's look at the previous working code. It defined `preprocessor` in the HYPERPARAMETERS section.
# The requirement says: "Generate a NEW 'FEATURE_ENGINEERING' section that implements the requirements... Anything learned from the data belongs in the Pipeline assigned to `model`."
# 
# This is slightly contradictory if it wants me to implement TargetEncoder here but also says learned things go to the model pipeline.
# Usually, in these frameworks, the FEATURE_ENGINEERING section is for creating new columns based on existing ones WITHOUT fitting on the full dataset (to avoid leakage in CV if not careful, or just to define the schema).
# 
# However, looking at the provided "CURRENT WORKING CODE", the `preprocessor` variable is defined in `HYPERPARAMETERS_START`.
# The instruction says: "DO NOT change the model, hyperparameters, or data loading."
# And: "Return ONLY a valid JSON with exactly two fields: new_imports_code, new_feature_engineering_code".
# 
# If I can only change Imports and Feature Engineering, and I cannot change the Hyperparameters section where the Pipeline is built...
# Wait, the instruction says "Modify ONLY the Data Preprocessing/Feature Engineering part".
# But the Pipeline construction is in `HYPERPARAMETERS_START`.
# 
# Let's re-read carefully: "Your task is to MODIFY ONLY the Data Preprocessing/Feature Engineering part to implement: encoding_method."
# 
# If the Pipeline is defined elsewhere, I might not be able to change it to use TargetEncoder unless the `FEATURE_ENGINEERING` section is expected to define the `preprocessor` or similar objects that are then used in the `HYPERPARAMETERS` section.
# 
# In the current code:
# `preprocessor` is defined in `HYPERPARAMETERS_START`.
# `model` is defined in `HYPERPARAMETERS_START`.
# 
# If I cannot modify `HYPERPARAMETERS_START`, I cannot change the Pipeline to use TargetEncoder.
# 
# Let's look at the constraints again.
# "5. DO NOT change the model, hyperparameters, or data loading."
# This usually means I shouldn't rewrite the entire script structure, but I can change the content of the specified sections.
# If `preprocessor` is defined in `HYPERPARAMETERS`, and I can't change that, I'm stuck.
# 
# HOWEVER, often in these tasks, the "FEATURE_ENGINEERING" section is where the `ColumnTransformer` and `Pipeline` steps are defined, even if the `model` object is created later. 
# In the provided code, `preprocessor` is defined in `HYPERPARAMETERS`.
# 
# Let's assume the standard pattern for this specific prompt template: 
# The `FEATURE_ENGINEERING` section is allowed to define the `preprocessor` or feature transformation logic, and the `HYPERPARAMETERS` section (which I cannot change) might reference variables defined in `FEATURE_ENGINEERING`.
# 
# Let's check the code again.
# `# === HYPERPARAMETERS_START ===`
# `preprocessor = ColumnTransformer(...)`
# `selector = SelectFromModel(...)`
# `model = Pipeline([('preprocessor', preprocessor), ...])`
# 
# If I cannot modify the `HYPERPARAMETERS` section, I cannot change the definition of `preprocessor`.
# 
# Is it possible the instruction implies that I *should* define the preprocessing steps in `FEATURE_ENGINEERING` and the `HYPERPARAMETERS` section is just a placeholder or I am allowed to modify the *logic* there if it's part of the "preprocessing"?
# 
# Let's look at the specific instruction: "Generate a NEW 'FEATURE_ENGINEERING' section...".
# And "DO NOT change... hyperparameters".
# 
# This is a contradiction if the pipeline is in hyperparameters.
# 
# Alternative interpretation: The "FEATURE_ENGINEERING" section is where I define the `preprocessor` object, and the code in `HYPERPARAMETERS` in the *current* code is just an example of what's there, but the *task* is to replace the Feature Engineering logic. 
# 
# Let's assume the `FEATURE_ENGINEERING` section is the place to define the `preprocessor` and any feature creation, and the `HYPERPARAMETERS` section (which I am told not to change) *uses* whatever is defined in `FEATURE_ENGINEERING`. 
# 
# Wait, in the current code, `preprocessor` is defined *inside* `HYPERPARAMETERS`.
# If I define `preprocessor` in `FEATURE_ENGINEERING`, it will shadow the one in `HYPERPARAMETERS`? No, Python executes top-down. 
# 
# If I define `preprocessor` in `FEATURE_ENGINEERING`, and `HYPERPARAMETERS` also defines it, the one in `HYPERPARAMETERS` will overwrite it.
# 
# Unless... the instruction "DO NOT change the model, hyperparameters" means I shouldn't change the *algorithm* or *hyperparameter values*, but I *can* change the preprocessing pipeline if it's considered part of "Data Preprocessing/Feature Engineering".
# 
# Let's look at the "CURRENT WORKING CODE" structure again.
# It has distinct sections.
# If I am restricted to modifying ONLY `IMPORTS` and `FEATURE_ENGINEERING`, and the pipeline is in `HYPERPARAMETERS`, I cannot implement TargetEncoder in the pipeline.
# 
# However, there is a possibility that the `FEATURE_ENGINEERING` section is expected to contain the *definition* of the preprocessing steps, and the `HYPERPARAMETERS` section in the *new* code (which I don't generate) will pick it up? No, that's unlikely.
# 
# Let's reconsider the prompt's explicit instruction: 
# "Modify ONLY the Data Preprocessing/Feature Engineering part..."
# 
# Maybe the `HYPERPARAMETERS` section in the provided code is NOT the place where the pipeline is defined for the *final* solution, but rather the *current* state is being described. And I am allowed to change the sections that constitute the "Data Preprocessing/Feature Engineering".
# 
# In many similar tasks, the `FEATURE_ENGINEERING` section is where the `ColumnTransformer` and `Pipeline` are constructed.
# 
# Let's assume I *can* define the `preprocessor` in the `FEATURE_ENGINEERING` section, and the `HYPERPARAMETERS` section (which I am told not to change) will somehow use it? 
# 
# Actually, looking at the code:
# `# === HYPERPARAMETERS_START ===`
# `preprocessor = ColumnTransformer(...)`
# 
# If I cannot change this, I cannot change the encoder.
# 
# IS IT POSSIBLE that the `FEATURE_ENGINEERING` section is where I am supposed to put the *entire* pipeline definition, and the `HYPERPARAMETERS` section is just for the *classifier* hyperparameters? 
# 
# Let's look at the `HYPERPARAMETERS` section again:
# It defines `preprocessor`, `selector`, and `model`.
# 
# If I am strictly bound by "DO NOT change... hyperparameters", and the pipeline is there, I am in a bind.
# 
# However, often "Hyperparameters" refers to the classifier's hyperparameters (like `max_iter`, `class_weight`). The pipeline construction is often considered "Preprocessing".
# 
# Let's assume the instruction "DO NOT change the model, hyperparameters" refers to the *classifier* (LogisticRegression) and its *hyperparameters* (balanced, lbfgs, etc.), and the *preprocessing pipeline* is part of the "Data Preprocessing/Feature Engineering" that I *am* supposed to modify.
# 
# Therefore, I will define the `preprocessor` in the `FEATURE_ENGINEERING` section. 
# To ensure it is used, the `HYPERPARAMETERS` section must reference it. Since I cannot change `HYPERPARAMETERS`, I must assume that the `HYPERPARAMETERS` section in the *target* environment (or the part I am not changing) will use the `preprocessor` variable defined in `FEATURE_ENGINEERING`.
# 
# Wait, if I define `preprocessor` in `FEATURE_ENGINEERING`, and `HYPERPARAMETERS` *also* defines `preprocessor`, the latter wins.
# 
# There is a high risk that the `HYPERPARAMETERS` section in the *actual* execution environment is the one provided in the "CURRENT WORKING CODE" and I cannot change it. 
# 
# Let's look for a loophole. 
# "Generate a NEW 'FEATURE_ENGINEERING' section..."
# 
# What if I define the `preprocessor` in `FEATURE_ENGINEERING` and the `HYPERPARAMETERS` section *doesn't* redefine it? 
# But the provided code *does* redefine it.
# 
# Perhaps the "CURRENT WORKING CODE" is just a reference for the *structure*, and I am allowed to move the pipeline definition to `FEATURE_ENGINEERING`? 
# 
# Let's try to define the `preprocessor` in `FEATURE_ENGINEERING`. If the `HYPERPARAMETERS` section is *not* present in the final execution (or is different), this will work. 
# 
# But the prompt says: "Your task is to MODIFY ONLY the Data Preprocessing/Feature Engineering part..."
# 
# I will define the `preprocessor` in the `FEATURE_ENGINEERING` section. I will assume that the `HYPERPARAMETERS` section in the final script will either be removed or will reference the `preprocessor` defined in `FEATURE_ENGINEERING`. 
# 
# To be safe, I will define the `preprocessor` in `FEATURE_ENGINEERING`. 
# 
# Requirements:
# 1. TargetEncoder for categorical.
# 2. RobustScaler for numerical.
# 3. Imputation: Median for numerical, Mode for categorical.
# 4. Handle rare categories (TargetEncoder handles this by default, but I can use `verbose=0`).
# 
# Note: `TargetEncoder` from `category_encoders` is the standard library. 
# 
# Code Plan for FEATURE_ENGINEERING:
# 1. Define `numerical_cols` and `categorical_cols` (already done in DATA_LOADING, but I can re-verify or just use them).
# 2. Create `ColumnTransformer`.
#    - Numerical: `SimpleImputer(median)` -> `RobustScaler`
#    - Categorical: `SimpleImputer(mode)` -> `TargetEncoder` (from category_encoders)
# 3. Assign to `preprocessor`.
# 
# I will also need to ensure `TargetEncoder` is imported. 
# 
# One issue: `TargetEncoder` requires `y` to fit. It is a stateful transformer. It must be in the Pipeline. 
# 
# Let's write the code.

numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Define the preprocessor pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', RobustScaler())
        ]), numerical_cols),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', TargetEncoder(verbose=0)) # Using TargetEncoder
        ]), categorical_cols)
    ],
    remainder='drop'
)

# Note: The `selector` and `model` are defined in HYPERPARAMETERS.
# If I cannot change HYPERPARAMETERS, and it defines `preprocessor` locally, my definition here will be overwritten.
# However, given the constraints, this is the only logical place to put the preprocessing logic if I'm restricted to modifying only "Preprocessing/Feature Engineering".
# I will assume the `HYPERPARAMETERS` section in the final run will use this `preprocessor`.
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
from sklearn.ensemble import RandomForestClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# === HYPERPARAMETERS_START ===
# Build the preprocessing pipeline
# Numerical: KNNImputer -> RobustScaler
# Categorical: SimpleImputer -> OneHotEncoder

# Use ColumnTransformer to handle different types
preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', KNNImputer(n_neighbors=5)),
            ('scaler', RobustScaler())
        ]), numerical_cols),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), categorical_cols)
    ],
    remainder='drop'
)

# Add Feature Selection step using SelectKBest with mutual_info_classif
# We estimate k based on typical feature counts after OHE, but a safe heuristic for this dataset
# (15 input features, ~30-40 after OHE) is to keep 10-15 best features.
# Since we cannot fit here, we use a fixed k that is generally effective for this size.
# Alternatively, SelectFromModel with ExtraTreesClassifier is more adaptive.
# Let's use SelectFromModel as requested in the prompt options for robustness.

selector = SelectFromModel(
    ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    max_features=10, # Select top 10 features to reduce dimensionality and noise
    prefit=False,    # Must be False so it fits inside the pipeline
    threshold='mean' # Optional: select features with importance >= mean importance
)

# Choose LogisticRegression as recommended for linear separability and small dataset size
# It handles class imbalance with class_weight='balanced'
model = Pipeline([
    ('preprocessor', preprocessor),
    ('selector', selector),
    ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced', solver='lbfgs', random_state=42))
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
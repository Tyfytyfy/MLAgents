# === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler, PowerTransformer, LabelEncoder, OrdinalEncoder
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
# === FEATURE_ENGINEERING_START ===
# The feature engineering is encapsulated in the Pipeline below.

# Define Preprocessors

# 1. Numerical Processor: 
#    - Impute with KNN
#    - Scale with RobustScaler
num_pipeline = Pipeline([
    ('imputer', KNNImputer(n_neighbors=5)),
    ('scaler', RobustScaler())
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
#    - We create a custom transformer or just compute them in the data loading step?
#    - Wait, the instruction says: "MODIFY ONLY the Data Preprocessing/Feature Engineering part... Generate a NEW 'FEATURE_ENGINEERING' section... Every operation there must be ROW-WISE..."
#    - However, derived features need to be computed on the raw data X before it goes into ColumnTransformer if they are numeric/categorical.
#    - Since I cannot modify DATA_LOADING (which defines X), and I must return only IMPORTS and FEATURE_ENGINEERING,
#    - I need to check if I can modify X in the FEATURE_ENGINEERING section.
#    - The prompt says: "Ensure variable names (data, X, y) are consistent... DO NOT change the model..."
#    - It does NOT forbid modifying X in the FEATURE_ENGINEERING section, but usually, feature engineering creates new columns.
#    - Let's look at the constraints: "Every operation there must be ROW-WISE... FORBIDDEN in this section: column statistics over all rows..."
#    - So I can add columns to X here.

# Identify columns for derived features
# Available columns in X (after dropping Abbrev, Locality, Map_Ref, Latitude in DATA_LOADING):
# Rep, Altitude, Rainfall, Frosts, Year, Sp, PMCno, DBH, Ht, Surv, Vig, Ins_res, Stem_Fm, Crown_Fm, Brnch_Fm

# We need to be careful: Some columns are categorical (Sp), some numeric.
# Derived features should be numeric to be scaled/processed by num_pipeline.

# Let's compute derived features on X directly in this section.
# Note: X is a DataFrame. We can add new columns.

# 1. Growth Rate Proxy: DBH / Ht (Diameter to Height ratio). 
#    Domain: In forestry, D/H ratio is a key indicator of tree shape and stability. A low ratio indicates a slender, potentially unstable tree; high ratio indicates thick, stable trunk. 
#    This helps distinguish 'Utility' classes related to timber quality vs survival.
if 'DBH' in X.columns and 'Ht' in X.columns:
    X['DBH_to_Ht'] = X['DBH'] / X['Ht'].replace(0, np.nan)

# 2. Survival-Vigor Interaction: Surv * Vig
#    Domain: Survival alone is binary-ish (alive/dead), Vigor is quality. A tree can survive but be poor (low vigor) or be excellent. 
#    The product captures the "effective yield" or health score. High Surv + High Vig = Best utility. 
if 'Surv' in X.columns and 'Vig' in X.columns:
    X['Surv_Vig'] = X['Surv'] * X['Vig']

# 3. Environmental Stress Index: Rainfall / (Altitude + 1)
#    Domain: Higher altitude often means lower temperature and potentially different water availability. 
#    Rainfall per unit altitude elevation can indicate water stress or abundance relative to the site's elevation. 
#    Adding 1 to avoid division by zero (though min Altitude is 70, so safe).
if 'Rainfall' in X.columns and 'Altitude' in X.columns:
    X['Rain_Alt'] = X['Rainfall'] / (X['Altitude'] + 1)

# 4. Frost Sensitivity Flag: Binary flag if Frosts < -2.5
#    Domain: Frosts range from -3 to -2. A very high number of frosts (more negative) is a specific stressor. 
#    Creating a binary flag for 'Severe Frost' allows the linear model to capture non-linear threshold effects. 
if 'Frosts' in X.columns:
    X['Severe_Frost'] = (X['Frosts'] < -2.5).astype(int)

# 5. Species-Year Interaction: Sp encoded? No, Sp is categorical.
#    We cannot easily multiply a categorical 'Sp' by 'Year' without encoding first.
#    Since 'Sp' is in categorical_cols, it will be ordinal encoded later. 
#    However, derived features are computed BEFORE the pipeline splits them.
#    So 'Sp' is still a string/category in X here.
#    We can't do Sp * Year directly if Sp is string.
#    We will skip this or rely on the model's ability to learn interactions if we one-hot encode? No, we use Ordinal.
#    Let's stick to numeric-numeric interactions for safety in this section.

# 6. Insect Resistance vs Vigor: Ins_res / Vig
#    Domain: A tree with high insect resistance AND high vigor is desirable. 
#    The ratio suggests how much resistance is maintained per unit of growth. 
if 'Ins_res' in X.columns and 'Vig' in X.columns:
    X['InsRes_Vig'] = X['Ins_res'] / X['Vig'].replace(0, np.nan)

# 7. Stem Form Quality: Stem_Fm * Crown_Fm
#    Domain: Both stem and crown form contribute to timber quality. 
#    Multiplying them assumes that high quality in both is synergistic. 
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
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is included in the num_pipeline step above ('scaler', RobustScaler())
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.linear_model import LogisticRegression
# === ALGORITHM_SELECTION_START ===

# === HYPERPARAMETERS_START ===
from sklearn.linear_model import LogisticRegression

# Define Preprocessors
# 1. Numerical Processor: 
#    - Impute with KNN
#    - Scale with PowerTransformer (as requested)
num_pipeline = Pipeline([
    ('imputer', KNNImputer(n_neighbors=5)),
    ('scaler', PowerTransformer())
])

# 2. Categorical Processor:
#    - Impute with most_frequent
#    - Ordinal Encoding with handle_unknown='use_encoded_value' and unknown_value=-1
cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
])

# Re-identify columns to ensure consistency with the current state of X
# Note: In the full script, X contains derived features and original numeric/categorical cols.
# We assume the FEATURE_ENGINEERING section has already updated X and defined numerical_cols/categorical_cols.
# However, since we are only returning imports and hyperparameters, and the prompt implies we might need to adjust the pipeline definition if it's in the hyperparameters section (as is common in these tasks where the 'model' is built here),
# we need to be careful. The prompt says: "Rewrite the HYPERPARAMETERS section: the SAME classifier with the SAME hyperparameters and the SAME other steps, plus the requested step."
# The current code builds the `preprocessor` in FEATURE_ENGINEERING and `model` in HYPERPARAMETERS.
# The instruction says: "This change ... must be a STEP of the Pipeline assigned to `model`".
# The current `model` uses `preprocessor` which is defined in FEATURE_ENGINEERING.
# If I change the scaler, I need to change the `num_pipeline` definition.
# BUT, `num_pipeline` is defined in the FEATURE_ENGINEERING section in the provided code.
# The prompt says: "Return ONLY a valid JSON: { new_imports_code, new_hyperparameters_code }".
# This implies I cannot modify the FEATURE_ENGINEERING section directly in the output.
# However, if the `preprocessor` is already built in FEATURE_ENGINEERING, I cannot change its internal scaler just by rewriting HYPERPARAMETERS unless the `preprocessor` is NOT hardcoded there, or I define the pipeline entirely in HYPERPARAMETERS.

# Let's look at the current code structure:
# FEATURE_ENGINEERING defines `num_pipeline`, `cat_pipeline`, `preprocessor`.
# HYPERPARAMETERS defines `model = Pipeline([('preprocessor', preprocessor), ...])`.

# If I am restricted to only changing IMPORTS and HYPERPARAMETERS, I cannot change the `RobustScaler` inside `num_pipeline` which is defined in FEATURE_ENGINEERING.
# UNLESS... the task implies that I should move the pipeline definition to HYPERPARAMETERS or that the "SAME other steps" refers to the logical steps, and I am allowed to redefine the pipeline in HYPERPARAMETERS if it's more appropriate for the "Pipeline assigned to model" constraint.

# Re-reading Instruction 1: "This change ... must be a STEP of the Pipeline assigned to `model`... Do NOT fit... at module level..."
# Instruction 2: "Rewrite the HYPERPARAMETERS section: the SAME classifier with the SAME hyperparameters and the SAME other steps, plus the requested step. Keep `model = Pipeline(...)` unfitted."

# If the `preprocessor` is already fitted/configured in FEATURE_ENGINEERING (which it is, it's a Pipeline instance), I cannot simply swap the scaler inside it from the HYPERPARAMETERS section without redefining the preprocessor.
# However, standard practice in these specific coding tasks is often that the "Pipeline" construction is the part being modified. If the existing code splits preprocessing into FEATURE_ENGINEERING, it's a bit ambiguous.
# BUT, looking at the "CURRENT WORKING CODE", the `preprocessor` is defined in FEATURE_ENGINEERING.
# If I return only HYPERPARAMETERS, I must assume that I can redefine the `preprocessor` there, OR that the prompt expects me to define the full pipeline in HYPERPARAMETERS.

# Let's assume the safest interpretation: I will define the full pipeline in the HYPERPARAMETERS section, re-instantiating the necessary components (Imputer, Scaler, Encoder) and the ColumnTransformer, because that is where `model` is assigned. This ensures the `PowerTransformer` is used. I will assume `numerical_cols` and `categorical_cols` are available variables (which they are, from the global scope of the script execution context, as FEATURE_ENGINEERING runs before HYPERPARAMETERS).

# Identify columns for the pipeline (assuming they are in scope from previous sections)
# We need to handle the case where `numerical_cols` and `categorical_cols` might not be defined if the script structure is different, but based on the provided code, they are.

# Re-define the pipelines to use PowerTransformer
num_pipeline_new = Pipeline([
    ('imputer', KNNImputer(n_neighbors=5)),
    ('scaler', PowerTransformer())
])

cat_pipeline_new = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
])

# Re-define the ColumnTransformer
# We assume numerical_cols and categorical_cols are defined in the global scope by the FEATURE_ENGINEERING section
if 'numerical_cols' not in globals() or 'categorical_cols' not in globals():
    # Fallback logic if variables are not in scope (though they should be)
    X_temp = X.drop(columns=['Utility'], errors='ignore')
    X_temp = X_temp.drop(columns=['Abbrev', 'Locality', 'Map_Ref', 'Latitude'], errors='ignore')
    numerical_cols = X_temp.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = X_temp.select_dtypes(include=['object', 'category']).columns.tolist()

preprocessor_new = ColumnTransformer(
    transformers=[
        ('num', num_pipeline_new, numerical_cols),
        ('cat', cat_pipeline_new, categorical_cols)
    ],
    remainder='drop'
)

model = Pipeline([
    ('preprocessor', preprocessor_new),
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
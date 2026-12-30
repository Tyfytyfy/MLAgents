# === IMPORTS_START ===
# === IMPORTS_START ===
import pandas as pd
import numpy as np
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.impute import SimpleImputer
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===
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
# === HYPERPARAMETERS_START ===
# Define column types based on the original data structure (before dropping/encoding)
# Note: We must define these lists relative to the input X passed to the pipeline.
# Since the pipeline receives raw X (after basic drops if any, but here we assume it receives the pre-processed X from FEATURE_ENGINEERING or raw data depending on framework flow).
# Looking at the provided code structure:
# 1. DATA_LOADING drops some columns.
# 2. FEATURE_ENGINEERING imputes and encodes.
# 3. The model is trained on the result of FEATURE_ENGINEERING.

# HOWEVER, the instructions say: "This change LEARNS FROM DATA, so it must be a STEP of the Pipeline assigned to model... Do NOT fit, transform or select anything at module level on X / y."
# This implies the Pipeline should handle the preprocessing (imputation, encoding, scaling, balancing) itself, or the existing FEATURE_ENGINEERING section should be minimal/removed if the pipeline does it.
# But the instructions also say: "Return ONLY a valid JSON... new_imports_code... new_hyperparameters_code".
# And: "Modify ONLY the Data Preprocessing/Feature Engineering part..."
# Wait, the prompt says: "Your task is to MODIFY ONLY the Data Preprocessing/Feature Engineering part to implement: class_balancing."
# BUT it also says: "INSTRUCTIONS: 1. This change LEARNS FROM DATA, so it must be a STEP of the Pipeline assigned to model..."
# This creates a conflict. If I modify FEATURE_ENGINEERING, I can't add a pipeline step there. If I add a pipeline step, I must change HYPERPARAMETERS.
# The instruction "Return ONLY a valid JSON... new_imports_code... new_hyperparameters_code" strongly suggests I should output the new Imports and the new Hyperparameters section content.
# The "Modify ONLY..." part might be a generic instruction that conflicts with the specific "INSTRUCTIONS" below it.
# The specific INSTRUCTIONS say:
# 1. Change must be in the Pipeline assigned to `model`.
# 2. Rewrite HYPERPARAMETERS section.
# 3. Return new_imports_code and new_hyperparameters_code.

# Therefore, I will construct a Pipeline that handles:
# 1. Imputation (SimpleImputer)
# 2. Encoding (OneHotEncoder or TargetEncoder? The plan says Target Encoding, but imblearn pipeline with TargetEncoder is tricky without custom steps. The previous code used get_dummies. The plan says "Target Encoding with regularization". However, implementing a custom TargetEncoder step in a standard sklearn/imblearn pipeline is complex. Let's look at the "Plan" again. "Encode categorical variables using Target Encoding...". But standard libraries don't have a simple `TargetEncoder` step in `imblearn.pipeline` without `category_encoders` package. I should check if `category_encoders` is allowed. It's not in the imports. I should stick to standard sklearn/imblearn unless specified. The previous code used `pd.get_dummies`.
# Let's re-read carefully: "Focus: class_balancing... SMOTE zastosowane wewnątrz foldu... class_weight='balanced'... RandomUnderSampler..."
# The plan mentions Target Encoding, but the *mandatory* requirement is class balancing via SMOTE/UnderSampler in the pipeline.
# I will use `OneHotEncoder` as it's standard and works in pipelines, or `OrdinalEncoder` + `RobustScaler`? No, `OneHotEncoder` is safer for tree-based models if we don't have `category_encoders`.
# Actually, the previous code used `pd.get_dummies`. To put this in a pipeline, I need `OneHotEncoder`.
# Let's assume the input X to the model contains both numeric and categorical columns (unencoded), because the previous `FEATURE_ENGINEERING` section did the encoding. If I move everything to the pipeline, I should probably revert `FEATURE_ENGINEERING` to just dropping columns, or leave it as is and assume the pipeline works on the *encoded* data? 
# No, a pipeline with SMOTE/UnderSampler *must* operate on data that allows resampling. If the data is already one-hot encoded, SMOTE works fine on the numeric matrix.
# If I assume the `FEATURE_ENGINEERING` section in the original code is still there and produces numeric data, then the `model` (Pipeline) just needs to do balancing.
# BUT, the instruction says "Do NOT fit... at module level". The original code fits imputation/encoding in `FEATURE_ENGINEERING` (module level). This violates the new instruction if I keep it.
# So, I must move the preprocessing into the Pipeline.

# Steps in Pipeline:
# 1. Imputation: SimpleImputer (strategy='median' for numeric, 'most_frequent' for categorical? SimpleImputer handles both if we use ColumnTransformer).
# 2. Preprocessing: ColumnTransformer with Imputer + Encoder for categoricals, Imputer + Scaler for numerics.
# 3. Balancing: SMOTE or RandomUnderSampler. The plan says "SMOTE... or RandomUnderSampler". The prompt says "SMOTE zastosowane...; class_weight...; RandomUnderSampler...". It lists options. I will use SMOTE as it's explicitly mentioned first in the focus description and is common for boosting/trees. Or better, `SMOTE`.
# 4. Classifier: RandomForestClassifier with `class_weight='balanced'` (as requested in focus description "class_weight='balanced' w estymatorze").

# Columns:
# Numeric: ['job_number', 'press', 'unit_number', 'plating_tank', 'proof_cut', 'viscosity', 'caliper', 'ink_temperature', 'humifity', 'roughness', 'blade_pressure', 'varnish_pct', 'press_speed', 'ink_pct', 'solvent_pct', 'ESA_Voltage', 'ESA_Amperage', 'wax', 'hardener', 'roller_durometer', 'current_density', 'anode_space_ratio', 'chrome_content']
# Categorical: ['customer', 'grain_screened', 'ink_color', 'proof_on_ctd_ink', 'blade_mfg', 'cylinder_division', 'paper_type', 'ink_type', 'direct_steam', 'solvent_type', 'type_on_cylinder', 'press_type', 'cylinder_size', 'paper_mill_location']

# Wait, the original code dropped some columns: ['ink_color', 'blade_mfg', 'cylinder_division', 'direct_steam', 'job_number', 'press', 'unit_number']
# The instruction says: "Features to drop: ['ink_color', 'blade_mfg', 'cylinder_division', 'direct_steam', 'job_number', 'press', 'unit_number']"
# I should include a `drop` step or handle it in the transformer.
# Easiest is to use `ColumnTransformer` and only include the columns I want to keep, or use `FunctionTransformer` to drop first.

# Let's define the columns to KEEP.
# All numeric cols: 
num_cols = ['plating_tank', 'proof_cut', 'viscosity', 'caliper', 'ink_temperature', 'humifity', 'roughness', 'blade_pressure', 'varnish_pct', 'press_speed', 'ink_pct', 'solvent_pct', 'ESA_Voltage', 'ESA_Amperage', 'wax', 'hardener', 'roller_durometer', 'current_density', 'anode_space_ratio', 'chrome_content']
# (Excluded: job_number, press, unit_number)

# All categorical cols:
# Total categorical: customer, grain_screened, ink_color, proof_on_ctd_ink, blade_mfg, cylinder_division, paper_type, ink_type, direct_steam, solvent_type, type_on_cylinder, press_type, cylinder_size, paper_mill_location
# Excluded: ink_color, blade_mfg, cylinder_division, direct_steam
# Kept: customer, grain_screened, proof_on_ctd_ink, paper_type, ink_type, solvent_type, type_on_cylinder, press_type, cylinder_size, paper_mill_location

# Pipeline Structure:
# 1. Preprocessor (ColumnTransformer)
#    - Numeric: SimpleImputer(median) -> RobustScaler
#    - Categorical: SimpleImputer(most_frequent) -> OneHotEncoder(handle_unknown='ignore')
# 2. Balancer: SMOTE(random_state=42)  # Or RandomUnderSampler. I'll use SMOTE as it's often preferred for small datasets if not too imbalanced, and mentioned first.
# 3. Classifier: RandomForestClassifier(class_weight='balanced', ...)

# Note on SMOTE: SMOTE requires numeric features. OneHotEncoder produces numeric. So the order Preprocessor -> SMOTE -> Classifier is valid.

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as SkPipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier

numeric_features = ['plating_tank', 'proof_cut', 'viscosity', 'caliper', 'ink_temperature', 'humifity', 'roughness', 'blade_pressure', 'varnish_pct', 'press_speed', 'ink_pct', 'solvent_pct', 'ESA_Voltage', 'ESA_Amperage', 'wax', 'hardener', 'roller_durometer', 'current_density', 'anode_space_ratio', 'chrome_content']
categorical_features = ['customer', 'grain_screened', 'proof_on_ctd_ink', 'paper_type', 'ink_type', 'solvent_type', 'type_on_cylinder', 'press_type', 'cylinder_size', 'paper_mill_location']

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)) # sparse_output=False to ensure dense array for SMOTE
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

# Use imblearn Pipeline to allow sampling step
model = ImbPipeline([
    ('preprocessor', preprocessor),
    ('sampler', SMOTE(random_state=42)),
    ('classifier', RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_split=5, min_samples_leaf=2, class_weight='balanced', random_state=42))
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
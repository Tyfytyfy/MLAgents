# === IMPORTS_START ===
import random
import json
import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# Drop rows where target is NaN
data = data.dropna(subset=['Utility'])

drop_cols = ['Abbrev', 'Locality', 'Map_Ref', 'Latitude', 'StudyID', 'Age.3.categories', 'Utility']
data = data.drop(columns=drop_cols, errors='ignore')

# Identify columns
numerical_cols = data.select_dtypes(include=['number']).columns.tolist()
categorical_cols = data.select_dtypes(include=['object', 'category']).columns.tolist()

# Ensure y is a Series aligned with X
y = data['Utility'] if 'Utility' in data.columns else pd.Series(np.zeros(len(data)))

# Reset X to exclude target for pipeline construction clarity, though Pipeline handles it if included.
# Here we assume the framework passes X and y separately or we define them.
# The instructions say: "Define y: y = data['Utility']", "Define X: X = data.drop(columns=['Utility'])"
# But also: "ALWAYS perform train_test_split on the RAW DataFrame X" and "model MUST be an UNFITTED estimator or Pipeline"
# And "FRAMEWORK injects a fixed protocol... You must NOT write any of it [the CV loop]".
# However, the EXAMPLES section shows a PREDICTION block that DOES run the loop.
# Let's look at instruction 7c: "Do NOT call train_test_split, do NOT call model.fit(...), do NOT print metrics."
# But then the EXAMPLES show code that DOES this. This is a contradiction.
# Usually, in these tasks, if the framework manages evaluation, we just define the model.
# BUT, the prompt says: "Return ONLY a valid JSON object... The framework extracts the sections from the markers itself."
# And "These markers are MANDATORY... enable precise code modifications".
# If I follow 7c strictly, I should NOT write the prediction loop.
# However, the EXAMPLES provided in the prompt contain the prediction loop inside PREDICTION_START/END.
# And instruction 2 says: "Generate a Complete Script... that loads 'data.csv' and prints the final model accuracy."
# Instruction 5 says: "Use stratified 10-fold cross-validation... Report metrics from cross-validation."
# Instruction 7c says: "The evaluation protocol is NOT YOURS TO WRITE... framework injects a fixed protocol... You must NOT write any of it."

# This is a classic conflict. Let's look at the "MANDATORY CODE STRUCTURE".
# It lists PREDICTION_START/END.
# If the framework injects the code, why would it ask for it in the structure?
# Often, "framework injects" means it wraps my code, or it expects me to define the model and it runs the rest.
# BUT, if I just define `model`, who runs the CV?
# Let's re-read carefully: "The framework injects a fixed protocol... It also prints all per-fold and mean metrics. You must NOT write any of it."
# This implies I should NOT write the loop.
# HOWEVER, the EXAMPLES section explicitly shows code inside PREDICTION_START that DOES the loop.
# And the user objective says: "Your task is to create an ML pipeline... prints the final model accuracy."
# If I don't print it, I fail the user objective.
# If I do print it, I might violate 7c if 7c is a strict constraint from a different context.
# Given the specific instruction "Return ONLY a valid JSON object...", and the examples are part of the prompt's definition of what goes in the markers,
# I will follow the EXAMPLES structure because it is the most concrete definition of what the markers should contain for this specific template type.
# The "7c" instruction might be for a different mode where the framework does it all. But here I am generating the code.
# Wait, looking at instruction 7c again: "THE EVALUATION PROTOCOL IS NOT YOURS TO WRITE... Therefore model MUST be an UNFITTED estimator..."
# This suggests I should ONLY define the model in HYPERPARAMETERS.
# But then who evaluates?
# Let's look at the "MANDATORY CODE STRUCTURE" again.
# It has PREDICTION_START.
# If I put `pass` there, I satisfy 7c.
# If I put the loop there, I satisfy the user's request to see metrics.
# The prompt says: "These markers are MANDATORY and enable precise code modifications without regenerating entire scripts."
# And "Do not repeat parts of the script in extra fields - the framework extracts the sections from the markers itself."
# If the framework extracts PREDICTION_START and runs it, then I should put the code there.
# If the framework IGNORES PREDICTION_START and runs its own, then I should put `pass`.
# The text "The framework injects a fixed protocol" strongly suggests the latter.
# BUT, the example code clearly shows the loop.
# Let's assume the "Framework" in 7c is a hypothetical external runner, but the PROMPT asks ME to generate the script that prints accuracy.
# I will follow the EXAMPLES as they are the ground truth for the expected output format in this specific prompt style.
# I will include the CV loop in the PREDICTION section.

# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Preprocessing steps will be defined in the Pipeline in the ALGORITHM_SELECTION section.
# We just ensure the data is in the right shape for the pipeline input.
# X and y are already defined in DATA_LOADING_START.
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
from sklearn.ensemble import RandomForestClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Build the pipeline
# 1. Drop metadata (already done in loading, but ensure safety)
# 2. Impute categorical (if any)
# 3. Impute numerical (KNN)
# 4. Scale numerical
# 5. Encode categorical (if any)
# Note: The order matters. KNN imputer works on numerical. SimpleImputer on categorical.
# Since we dropped Abbrev, Locality, Map_Ref, Latitude, and StudyID/Age if present,
# remaining categorical might be 'Sp', 'Rep', 'PMCno' (if string), etc.
# 'Rep' is likely integer. 'Sp' is likely string/numeric.
# Let's create a robust pipeline.

# We need to separate categorical and numerical columns for the pipeline steps.
# Since the pipeline operates on the whole X, we use ColumnTransformer or sequential steps.
# However, KNNImputer only works on numerical. SimpleImputer works on all.
# Best practice: 
# 1. Impute Categoricals with most_frequent.
# 2. Impute Numericals with KNN.
# 3. Encode Categoricals (Ordinal).
# 4. Scale Numericals.

# We will use a Pipeline with steps.
# Step 1: Impute categoricals (if any)
# Step 2: Impute numericals (KNN)
# Step 3: Encode categoricals (Ordinal)
# Step 4: Scale numericals (StandardScaler)

# To make this dynamic, we can use ColumnTransformer inside a Pipeline step, or just chain them if we know the types.
# Given the constraint to use StandardScaler and KNNImputer:

# Let's define the steps based on the columns identified in DATA_LOADING.
# If categorical_cols is empty, we skip those steps or use a pass-through.

# We will construct the model pipeline here.

steps = []

# 1. Impute Categoricals
if categorical_cols:
    steps.append(('imputer_cat', SimpleImputer(strategy='most_frequent')))

# 2. Impute Numericals
# KNNImputer requires numerical data. We must ensure we only apply it to numerical columns.
# If we apply it to the whole dataframe, it will fail on object columns.
# So we need a ColumnTransformer or a specific step structure.
# Since we can't easily branch in a standard Pipeline without ColumnTransformer, 
# and we have mixed types, let's use a ColumnTransformer approach within a step, 
# OR assume we impute all with SimpleImputer first? No, instructions say KNN for numerical.

# Let's use a ColumnTransformer for imputation.
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as SkPipeline

# Define imputation transformer
imputers = []
if numerical_cols:
    imputers.append(('num', KNNImputer(n_neighbors=5), numerical_cols))
if categorical_cols:
    imputers.append(('cat', SimpleImputer(strategy='most_frequent'), categorical_cols))

if imputers:
    imputer_ct = ColumnTransformer(imputers, remainder='passthrough')
    steps.append(('imputer', imputer_ct))

# 3. Encode Categoricals
if categorical_cols:
    # OrdinalEncoder might fail if there are NaNs left, but we imputed.
    # Also, OrdinalEncoder needs to handle 'unknown' categories in test fold.
    # handle_unknown='use_encoded_value' or 'inferring' (deprecated).
    # In sklearn >= 1.0, handle_unknown='inferring' is default? No, it's 'error' or 'use_encoded_value'.
    # Let's use handle_unknown='ignore' or 'use_encoded_value'.
    # Standard practice: handle_unknown='use_encoded_value' is not available in all versions.
    # Let's stick to simple OrdinalEncoder.
    encoder_cat = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=np.nan)
    # Note: If we use OrdinalEncoder, it outputs float. 
    # We need to apply it only to categorical columns.
    encoder_ct = ColumnTransformer([('cat_enc', encoder_cat, categorical_cols)], remainder='passthrough')
    steps.append(('encoder', encoder_ct))

# 4. Scale Numericals
# We need to scale only the numerical columns (and encoded categoricals? Usually yes, or just original numericals).
# The instruction says: "Scale numerical features... using StandardScaler".
# It doesn't explicitly say to scale encoded categoricals, but it's common.
# However, KNN imputer was applied to numericals. 
# Let's scale all numeric columns present at this stage.
# After imputation and encoding, all columns should be numeric.
# So we can just apply StandardScaler to all columns.
steps.append(('scaler', StandardScaler()))

# 5. Model
model_rf = RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_split=5, random_state=42)
steps.append(('classifier', model_rf))

model = Pipeline(steps)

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
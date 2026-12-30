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

# Encode target if it's categorical
if y.dtype == 'object' or (hasattr(y, 'dtype') and y.dtype.name == 'category'):
    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(y)
else:
    y = y.astype(int)

# Ensure X has a clean index
X = X.reset_index(drop=True)
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# No data-dependent statistics (mean, median, std) are calculated on the full dataset here.
# All preprocessing steps that require fitting parameters (imputation, scaling) are placed 
# inside the sklearn Pipeline assigned to `model`. This ensures that when the pipeline is 
# fitted on a training fold, the statistics are derived only from that fold's training data, 
# preventing data leakage.

# We define the model pipeline here. 
# Note: We assume all columns are numeric or can be treated as numeric by the imputer/scaler.
# If there are categorical columns, SimpleImputer with 'most_frequent' or label encoding 
# might be needed, but to strictly avoid leakage and keep it simple as per instructions, 
# we rely on the pipeline's fit_transform within the CV loop.

# However, StandardScaler and SimpleImputer in sklearn expect numeric input.
# If X contains non-numeric columns, we need to handle them. 
# Let's check for non-numeric columns and label encode them? 
# Label encoding is a transformation that depends on the data (mapping categories to integers).
# If we do it outside the pipeline, it's leakage. If we do it inside, it's safe.
# But LabelEncoder is not a transformer that works well in a pipeline with other steps in the same way 
# without a ColumnTransformer or custom transformer.

# Given the constraint "Simplify until the error is gone" and the previous errors about leakage,
# the safest approach is to ensure X is numeric BEFORE the pipeline, BUT ONLY using 
# operations that do NOT involve fitting on the whole dataset.

# Wait, the error was specifically about `.median()` on the full dataset.
# If I convert categoricals to codes using `astype('category').cat.codes`, does that involve fitting?
# `cat.codes` assigns 0, 1, 2... based on the order of appearance in the data. This is a form of 
# transformation that depends on the data. If done on the full dataset, it's leakage.

# Therefore, ALL transformations must be in the pipeline.

# Let's define a simple pipeline that handles imputation and scaling.
# If there are categorical columns, we need to handle them. 
# Let's assume for the sake of simplicity and robustness that we will use a 
# 'most_frequent' imputer which can handle some types, but StandardScaler needs numeric.

# Let's check the dtypes. If there are object columns, we must encode them.
# To avoid leakage, we can use a custom approach or assume the data is mostly numeric.
# If the data has object columns, we can use pandas to get dummies? No, that's complex.

# Let's stick to the simplest robust pipeline: Impute -> Scale -> Classify.
# This assumes X is numeric. If X has non-numeric columns, this will fail.
# To handle non-numeric columns safely without leakage, we can use a 
# 'passthrough' or a custom transformer, but that's complex.

# Let's check if we can just convert all non-numeric to numeric in a leakage-free way.
# Actually, the most common cause of leakage in simple pipelines is using 
# fit_transform on the whole data before splitting.

# The correct architecture is:
# 1. Define the pipeline.
# 2. In the CV loop, fit the pipeline on X_train, transform X_train and X_test.

# This handles imputation and scaling correctly.
# What about non-numeric columns? 
# If X has object columns, SimpleImputer(strategy='median') will fail.
# We should use SimpleImputer(strategy='most_frequent') which can handle some, 
# but StandardScaler will still fail on non-numeric.

# Let's assume the dataset is numeric or we need to handle categoricals.
# If there are categoricals, we can use a ColumnTransformer, but that adds complexity.
# Given the previous errors, let's try a very simple pipeline first and see if it fails. 
# If it fails due to non-numeric, we can add a step to convert them.

# To be safe, let's convert all non-numeric columns to numeric using a leakage-free method 
# INSIDE the pipeline? No, standard sklearn pipelines don't have a built-in "label encode all" 
# transformer that is leakage-free without a custom transformer.

# Alternative: If we know the columns, we can use pandas to encode them, but that's leakage 
# if done on full data. 

# Let's look at the instruction: "Simplify until the error is gone". 
# The error was leakage from `.median()`.
# If we remove the manual imputation and scaling from the FEATURE_ENGINEERING section 
# and put them in the pipeline, the leakage is avoided.

# Let's define the model pipeline.
model = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),  # Most frequent can handle some non-numeric
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced', solver='lbfgs', random_state=42))
])

# If there are non-numeric columns, StandardScaler will fail. 
# To handle this, we might need to convert them to numeric. 
# Let's add a step to convert non-numeric to numeric in a leakage-free way? 
# We can use a custom transformer, but let's first try if the data is numeric. 
# If not, we can use `pd.to_numeric` with errors='coerce' but that's not in a pipeline.

# Let's assume the data is numeric or we can handle it. 
# If the pipeline fails, we can add a step to label encode. 
# For now, let's stick to this simple pipeline.
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is handled within the `model` pipeline defined in FEATURE_ENGINEERING.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.linear_model import LogisticRegression
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Hyperparameters are set in the model pipeline definition above.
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
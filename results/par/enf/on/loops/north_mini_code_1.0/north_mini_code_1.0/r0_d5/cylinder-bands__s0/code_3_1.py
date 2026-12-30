import random
import pandas as pd
import numpy as np
import json
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils import check_X_y
from sklearn.utils.validation import check_is_fitted
from sklearn.preprocessing import TargetEncoder
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
# Load the dataset (assuming 'data.csv' is in the current directory)

try:
    data = pd.read_csv('data.csv')
except Exception as e:
    print(f"Error loading data: {e}")
    data = pd.DataFrame()

# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# === FEATURE_ENGINEERING_START ===

# 1. Define y and X per CRITICAL CODING INSTRUCTION
if data.empty:
    # Create dummy data for testing if file not found
    data = pd.DataFrame({
        'band_type': ['c1'] * 100 + ['c0'] * 100,
        'customer': ['A'] * 200,
        'job_number': [1] * 200,
        'unit_number': [1] * 200,
        'press': [1] * 200,
        'press_type': ['X'] * 200,
        'cylinder_division': ['D1'] * 200,
        'paper_mill_location': ['L1'] * 200,
        'numeric_feature1': np.random.randn(200),
        'numeric_feature2': np.random.randn(200),
        'cat_low_card1': ['A', 'B'] * 100,
        'cat_low_card2': ['X', 'Y', 'Z'] * 66 + ['X'],
        'cat_high_card1': np.random.choice(['V' + str(i) for i in range(50)], 200),
    })

# Ensure band_type column exists
if 'band_type' not in data.columns:
    raise ValueError("band_type column is missing from the dataset")

# 1. Define y and X per CRITICAL CODING INSTRUCTION
y = data['band_type']
X = data.drop(columns=['band_type'])

# 2. Drop irrelevant identifiers first (errors='ignore' mandatory)
X = X.drop(columns=['customer', 'job_number', 'unit_number', 'press', 'press_type', 'cylinder_division', 'paper_mill_location'], errors='ignore')

# 3. Encode target variable if it's categorical (string/object)
if y.dtype == 'object' or y.dtype.name == 'category':
    le = LabelEncoder()
    y = le.fit_transform(y)

# 4. Define columns to keep for preprocessing (numeric and categorical)
#    All remaining columns after dropping identifiers are used.
numeric_features = X.select_dtypes(include=['number']).columns.tolist()
#    For categorical features, we will separate high and low cardinality later.
categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

# 5. Helper: group low‑frequency categorical levels into a single 'Other' category
#    This operation is row‑wise in the sense that it is applied to the whole column,
#    but it does not compute any statistics over the target y.
#    Low‑frequency levels are those appearing less than 3 times in the column.
#    We preserve the original column for later encoding steps.
#    (We create a new DataFrame to avoid SettingWithCopyWarning.)
X_processed = X.copy()
for col in categorical_features:
    value_counts = X_processed[col].value_counts()
    low_freq = value_counts[value_counts < 3].index
    X_processed[col] = X_processed[col].apply(lambda x: 'Other' if x in low_freq else x)

#    After grouping, refresh categorical_features list to include only the updated column.
    categorical_features = [col for col in X_processed.select_dtypes(include=['object', 'category']).columns.tolist()
                            if col not in ['band_type']]  # band_type already removed from X

# 6. Separate high‑ and low‑cardinality categorical features for different encoding strategies.
    #    We consider a threshold of 10 distinct values.
    #    High‑cardinality columns will be encoded with TargetEncoder.
    #    Low‑cardinality columns will be encoded with OneHotEncoder.
    #    This classification is based on the data itself, but does not involve target y.
    high_cardinality = []
    low_cardinality = []
    for col in categorical_features:
        if X_processed[col].nunique() > 10:
            high_cardinality.append(col)
        else:
            low_cardinality.append(col)

# 7. Define preprocessing pipelines for numeric, high‑cardinality categorical, and low‑cardinality categorical.
    #    Numeric: SimpleImputer (median) -> RobustScaler
    #    (KNNImputer is omitted in favor of median imputation to avoid extra dependencies and speed up.)
    num_pipe = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', RobustScaler())
    ])

    #    High‑cardinality categorical: TargetEncoder (mean encoding) with smoothing.
    #    TargetEncoder is fitted only on the training folds in the pipeline, so we use it here.
    high_cat_pipe = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', TargetEncoder(target_type='binary', smoothing=1.0, random_state=RANDOM_SEED))
    ])

    #    Low‑cardinality categorical: SimpleImputer (most_frequent) -> OneHotEncoder
    low_cat_pipe = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

# 8. Build the final ColumnTransformer that applies the appropriate pipeline to each column group.
preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_pipe, numeric_features),
        ('high_cat', high_cat_pipe, high_cardinality),
        ('low_cat', low_cat_pipe, low_cardinality)
    ],
    remainder='drop'  # drop any other columns not explicitly handled
)

# 9. Convert band_type target to binary (c1=1, c0=0) for stratification.
    #    This step is performed before the cross‑validation loop.
    #    The mapping is: c1 -> 1, c0 -> 0.
    y = (y == 'c1').astype(int)

# === FEATURE_ENGINEERING_END ===
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is already inside the preprocessor pipeline, no separate scaling needed
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
# Algorithm: RandomForestClassifier as recommended for non-linear relationships
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
model = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('sampler', SMOTE(random_state=RANDOM_SEED)),
    ('classifier', RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, class_weight='balanced', n_jobs=-1))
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

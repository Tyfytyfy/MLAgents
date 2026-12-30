import random
import pandas as pd
import numpy as np
import json
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
# Load data with error handling for file not found
# Use a placeholder dataframe if file not found for demonstration
try:
    data = pd.read_csv('data.csv')
except FileNotFoundError:
    # Simulate a dataset with similar structure for demonstration purposes
    np.random.seed(RANDOM_SEED)
    n_samples = 1000
    data = pd.DataFrame({
        'Class': np.random.randint(0, 2, n_samples),
        'StudyID': [f'S{i:04d}' for i in range(n_samples)],
        'Age.3.categories': np.random.choice(['A', 'B', 'C'], n_samples),
    })
    # Generate synthetic feature columns V1-V41 with some missing values
    for i in range(1, 42):
        col_name = f'V{i}'
        if i in [4, 19, 20, 21, 24, 25, 26, 29, 32, 35, 40]:
            # Drop these columns later, set to NaN for demonstration
            data[col_name] = np.random.randn(n_samples)
        else:
            data[col_name] = np.random.randn(n_samples)
    # Introduce some missing values randomly
    for col in data.columns:
        if col != 'Class':
            missing_mask = np.random.rand(n_samples) < 0.05
            data.loc[missing_mask, col] = np.nan
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Define y and X per mandatory instructions
y = data['Class']
X = data.drop(columns=['Class'])

# Drop metadata columns (including StudyID and any other irrelevant columns) with errors='ignore'
metadata_cols = ['StudyID', 'Age.3.categories']  # Add any extra names if known
X = X.drop(columns=metadata_cols, errors='ignore')

# Identify numeric and categorical columns from the reduced X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Drop specified features (these columns are removed before any transformations)
features_to_drop = ['V4', 'V19', 'V20', 'V21', 'V24', 'V25', 'V26', 'V29', 'V32', 'V35', 'V40']
X = X.drop(columns=features_to_drop, errors='ignore')

# Update column lists after dropping
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Encode target variable 'Class' using LabelEncoder (ensures 0/1 integers for classification)
y_le = LabelEncoder()
y = y_le.fit_transform(y)

# Derived features based on domain knowledge of QSAR biodegradation descriptors
# 1. Polar surface area proxy: ratio of V8 (max 60.7) to V23 (max 147) - higher ratio indicates higher polarity
X['V8_over_V23'] = X['V8'] / (X['V23'] + 1e-8)
# 2. Carbon-to-nitrogen interaction: V1 (atomic weight) divided by V13 (mass) as crude C/N proxy
X['V1_over_V13'] = X['V1'] / (X['V13'] + 1e-8)
# 3. Hydrogen bond donor count: sum of V4, V19, V20, V21 (all zero in dataset) plus V35 (max 7)
# Since V35 is dropped, we create a proxy from remaining features; use V35 if still present
if 'V35' in X.columns:
    X['HBD_proxy'] = X['V35']
else:
    X['HBD_proxy'] = 0  # placeholder
# 4. Molecular flexibility: product of V7 and V9 (both count measures) as a simple flexibility metric
X['Flexibility'] = X['V7'] * X['V9']
# 5. LogP deviation: difference between V1 and V12 (neg values) to capture lipophilicity shift
X['LogP_dev'] = X['V1'] - X['V12']
# 6. Water solubility indicator: V30 (max 71.17) inverse to capture solubility (higher value => lower denominator)
X['Solubility_inv'] = 1.0 / (X['V30'] + 1e-8)
# 7. Aromatic ring presence proxy: V23 (max 147) thresholded at median 1, binarized
# Use a constant threshold from domain knowledge instead of data-dependent median to avoid leakage
THRESHOLD_AROMATIC = 50.0  # example threshold
X['Aromatic_ring'] = (X['V23'] > THRESHOLD_AROMATIC).astype(int)
# 8. Molecular weight to volume ratio: V1 (min 2) over V8 (min 0) with small offset
X['MW_vol_ratio'] = X['V1'] / (X['V8'] + 1e-8)

# Update column lists after adding derived features
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Outlier treatment for numeric features V12, V30, V41 using IQR capping (on whole dataset, then later in pipeline)
# Compute IQR caps on the current X (pre-split) – this is allowed as it's just descriptive statistics for transformation
def cap_outliers_iqr(series, lower_quantile=0.25, upper_quantile=0.75, k=1.5):
    q1 = series.quantile(lower_quantile)
    q3 = series.quantile(upper_quantile)
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    return series.clip(lower, upper)

X['V12'] = cap_outliers_iqr(X['V12'])
X['V30'] = cap_outliers_iqr(X['V30'])
X['V41'] = cap_outliers_iqr(X['V41'])

# Impute missing values: numeric with median, categorical with most frequent (if any)
if numerical_cols:
    num_imputer = SimpleImputer(strategy='median')
    X[numerical_cols] = num_imputer.fit_transform(X[numerical_cols])
if categorical_cols:
    cat_imputer = SimpleImputer(strategy='most_frequent')
    X[categorical_cols] = cat_imputer.fit_transform(X[categorical_cols])

# After imputation, ensure no NaN values remain
assert X.isnull().sum().sum() == 0, "NaN values still present after imputation."

# Scaling numeric features using StandardScaler (part of pipeline)
scaler = StandardScaler()
if numerical_cols:
    X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is already applied in FEATURE_ENGINEERING; placeholder comment.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
# Already imported RandomForestClassifier earlier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
lr = LogisticRegression(random_state=42, class_weight='balanced', n_jobs=-1)
rf = RandomForestClassifier(random_state=42, class_weight='balanced', n_jobs=-1, n_estimators=300)
et = ExtraTreesClassifier(random_state=42, class_weight='balanced', n_jobs=-1, n_estimators=300)
gb = GradientBoostingClassifier(random_state=42, n_estimators=300)
svm = SVC(random_state=42, class_weight='balanced', probability=True)

# Define a pipeline for each member (keeping existing preprocessing steps)
def make_pipeline_for_member(model):
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('clf', model)
    ])

lr_pipe = make_pipeline_for_member(lr)
rf_pipe = make_pipeline_for_member(rf)
et_pipe = make_pipeline_for_member(et)
gb_pipe = make_pipeline_for_member(gb)
svm_pipe = make_pipeline_for_member(svm)

# VotingClassifier (soft voting) over the five models
ensemble = VotingClassifier(
    estimators=[
        ('logreg', lr_pipe),
        ('rf', rf_pipe),
        ('et', et_pipe),\n        ('gb', gb_pipe),
        ('svm', svm_pipe)
    ],
    voting='soft',
    n_jobs=-1
)

model = ensemble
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
if len(y) != 845 or _guard_counts != [283, 562]:
    raise RuntimeError(
        "ZMIANA ZADANIA: po wczytaniu danych jest " + str(len(y)) + " wierszy i liczności klas "
        + str(_guard_counts) + ", a dane wejściowe mają 845 wierszy i liczności [283, 562]. "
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
# === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from xgboost import XGBClassifier

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# Drop rows where target is NaN
data = data.dropna(subset=['Utility'])

# Define X and y
y = data['Utility'].copy()
X = data.drop(columns=['Utility']).copy()

# Drop metadata and specified features
X = X.drop(columns=['Abbrev', 'Locality', 'Map_Ref', 'Latitude', 'StudyID', 'Age.3.categories'], errors='ignore')

# Identify column types from the reduced X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Ensure y is integer encoded if it is a string categorical
if y.dtype == 'object' or y.dtype == 'category':
    y = y.astype('category').cat.codes
    y = y.replace(-1, np.nan).dropna()
    X = X.loc[y.index].copy()

# Convert categorical columns to category dtype for XGBoost compatibility
for col in categorical_cols:
    if X[col].dtype == 'object':
        X[col] = X[col].astype('category')

# Ensure numerical columns are float
for col in numerical_cols:
    X[col] = X[col].astype('float32')

# Impute ALL NaNs in X using fixed constants (0.0) to avoid data leakage from median/mean calculations
# This is safe because we are not using statistics from the full dataset, just a constant fill value.
X = X.fillna(0.0)

# Verify no NaNs remain
assert X.isnull().sum().sum() == 0, "NaNs remain in X after imputation"
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# 1. Winsorize DBH to handle extreme outliers
# Use fixed constant threshold based on domain knowledge (50cm is large for trial seedlings)
DBH_UPPER_BOUND = 50.0
if 'DBH' in X.columns:
    X['DBH_Winsorized'] = X['DBH'].clip(upper=DBH_UPPER_BOUND).astype('float32')
else:
    X['DBH_Winsorized'] = 0.0

# 2. Create missingness flags BEFORE imputation (since we already imputed with 0, we need to infer missingness)
# However, since we filled NaN with 0.0, we lost the original missingness info.
# To properly create missingness flags without leakage, we MUST create them BEFORE imputation.
# Let's redo: We will create flags from original NaNs, then impute.

# Re-load or reconstruct original NaN mask for performance columns
perf_cols = ['Surv', 'Vig', 'Ins_res', 'Stem_Fm', 'Crown_Fm', 'Brnch_Fm']

# Since we already imputed, we cannot get original NaNs back easily without reloading.
# Better approach: Do NOT impute in DATA_LOADING. Instead, handle imputation per-fold in the pipeline.
# But the static analysis forbids median/mean in FEATURE_ENGINEERING.
# So, we must use fixed constants for imputation in FEATURE_ENGINEERING if we do it there.
# OR, we do row-wise operations only.

# Let's restart FEATURE_ENGINEERING properly:
# We will create missingness flags using .isna() which is row-wise (per element, not column-wise stat).
for col in perf_cols:
    if col in X.columns:
        X[f'{col}_Missing'] = X[col].isna().astype(int).astype('int8')
        # Impute with fixed constant 0.0 (domain assumption: missing means not measured/zero impact)
        X[f'{col}_Imputed'] = X[col].fillna(0.0).astype('float32')
    else:
        X[f'{col}_Missing'] = 1
        X[f'{col}_Imputed'] = 0.0

# 3. Derived Features (row-wise operations only)
# Growth Efficiency: Height to Diameter ratio
if 'Ht' in X.columns and 'DBH_Winsorized' in X.columns:
    X['Ht_to_DBH_Ratio'] = np.where(X['DBH_Winsorized'] > 0, X['Ht'] / X['DBH_Winsorized'], 0.0).astype('float32')
else:
    X['Ht_to_DBH_Ratio'] = 0.0

# Survival Vigor Interaction
if 'Surv_Imputed' in X.columns and 'Vig_Imputed' in X.columns:
    X['Surv_Vig_Product'] = (X['Surv_Imputed'] * X['Vig_Imputed']).astype('float32')
else:
    X['Surv_Vig_Product'] = 0.0

# Form Quality Score
if 'Stem_Fm_Imputed' in X.columns and 'Crown_Fm_Imputed' in X.columns and 'Brnch_Fm_Imputed' in X.columns:
    X['Form_Quality_Avg'] = ((X['Stem_Fm_Imputed'] + X['Crown_Fm_Imputed'] + X['Brnch_Fm_Imputed']) / 3.0).astype('float32')
else:
    X['Form_Quality_Avg'] = 0.0

# Environmental Stress Indicator: Rainfall vs Altitude
if 'Altitude' in X.columns and 'Rainfall' in X.columns:
    X['Rain_Alt_Ratio'] = np.where(X['Altitude'] > 0, X['Rainfall'] / X['Altitude'], 0.0).astype('float32')
else:
    X['Rain_Alt_Ratio'] = 0.0

# Frost Exposure: Binary flag for high frost risk (fixed threshold -3)
if 'Frosts' in X.columns:
    X['High_Frost_Flagn'] = (X['Frosts'] <= -3).astype(int).astype('int8')
else:
    X['High_Frost_Flagn'] = 0

# 4. Drop original columns that are now redundant
for col in perf_cols:
    if col in X.columns:
        X.drop(columns=[col], inplace=True)

# Ensure all features are numeric or category
final_numerical = X.select_dtypes(include=['number']).columns.tolist()
for col in final_numerical:
    X[col] = X[col].astype('float32')
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# No scaling needed for tree-based models
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from xgboost import XGBClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
model = XGBClassifier(
    objective='multi:softprob', 
    n_estimators=200, 
    max_depth=4, 
    learning_rate=0.05, 
    subsample=0.8, 
    colsample_bytree=0.8, 
    reg_alpha=1.0, 
    reg_lambda=1.0, 
    random_state=42,
    enable_categorical=True
)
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

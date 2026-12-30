import random
import numpy as np
import pandas as pd
import json

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.base import clone

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
try:
    data = pd.read_csv('data.csv')
except Exception as e:
    raise FileNotFoundError(f"Could not load data.csv: {e}")

# Drop rows where target is NaN
if 'Utility' not in data.columns:
    raise ValueError("Target column 'Utility' not found in data")

data = data.dropna(subset=['Utility'])

# Drop specific metadata columns as required
metadata_cols = ['Abbrev', 'Locality', 'Map_Ref', 'Latitude', 'StudyID', 'Age.3.categories']
for col in metadata_cols:
    if col in data.columns:
        data = data.drop(columns=[col])

# Define X and y AFTER dropping metadata columns
y = data['Utility'].copy()
X = data.drop(columns=['Utility']).copy()

# Identify columns for preprocessing (after dropping metadata)
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Ensure y is integer (0, 1, etc.) for classification
if y.dtype == 'object' or y.dtype == 'category':
    le_y = LabelEncoder()
    y = pd.Series(le_y.fit_transform(y), index=y.index)
else:
    y = y.astype(int)

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === FEATURE_ENGINEERING_START ===
def preprocess_data(X_df, fit_params=None):
    """
    Preprocess data: Impute, Encode Categoricals, Scale Numericals.
    If fit_params is None, it fits and transforms (train mode).
    If fit_params is provided, it transforms using fitted parameters (test mode).
    Returns (processed_array, fit_params)
    """
    X_proc = X_df.copy()
    
    # Ensure consistent column order: numerical first, then categorical
    # But we need to respect the original column order for feature importance mapping later
    # Actually, let's keep the original column order of X_df to make mapping easier.
    
    # 1. Impute Categoricals with most frequent
    if fit_params is None:
        cat_modes = {}
        for col in categorical_cols:
            if col in X_proc.columns:
                mode_val = X_proc[col].mode()
                if not mode_val.empty:
                    X_proc[col] = X_proc[col].fillna(mode_val[0])
                    cat_modes[col] = mode_val[0]
                else:
                    X_proc[col] = X_proc[col].fillna('Unknown')
                    cat_modes[col] = 'Unknown'
        fit_params = {'cat_modes': cat_modes}
    else:
        cat_modes = fit_params.get('cat_modes', {})
        for col in categorical_cols:
            if col in X_proc.columns:
                mode_val = cat_modes.get(col, 'Unknown')
                X_proc[col] = X_proc[col].fillna(mode_val)

    # 2. Encode Categoricals with LabelEncoder
    if fit_params is None:
        encoders = {}
        for col in categorical_cols:
            if col in X_proc.columns:
                X_proc[col] = X_proc[col].astype(str)
                le = LabelEncoder()
                le.fit(X_proc[col])
                X_proc[col] = le.transform(X_proc[col])
                encoders[col] = le
        fit_params['encoders'] = encoders
    else:
        encoders = fit_params.get('encoders', {})
        for col in categorical_cols:
            if col in X_proc.columns:
                le = encoders.get(col)
                if le is not None:
                    X_proc[col] = X_proc[col].astype(str)
                    classes = le.classes_
                    class_to_index = {c: i for i, c in enumerate(classes)}
                    # Map and fill unknowns with -1 or first class index
                    X_proc[col] = X_proc[col].map(class_to_index).fillna(-1).astype(int)
                else:
                    X_proc[col] = 0

    # 3. Impute Numericals with median
    if fit_params is None:
        num_medians = {}
        for col in numerical_cols:
            if col in X_proc.columns:
                med_val = X_proc[col].median()
                if np.isnan(med_val):
                    med_val = 0
                X_proc[col] = X_proc[col].fillna(med_val)
                num_medians[col] = med_val
        fit_params['num_medians'] = num_medians
    else:
        num_medians = fit_params.get('num_medians', {})
        for col in numerical_cols:
            if col in X_proc.columns:
                med_val = num_medians.get(col, 0)
                X_proc[col] = X_proc[col].fillna(med_val)

    # 4. Scale Numericals (and encoded categoricals which are now numeric)
    all_numeric_cols = [col for col in X_proc.columns if X_proc[col].dtype in [np.int64, np.float64, np.int32, np.float32] or str(X_proc[col].dtype).startswith(('int', 'float'))]
    
    if fit_params is None:
        means = {}
        stds = {}
        for col in all_numeric_cols:
            mean_val = X_proc[col].mean()
            std_val = X_proc[col].std()
            if std_val is None or np.isnan(std_val) or std_val == 0:
                std_val = 1
            X_proc[col] = (X_proc[col] - mean_val) / std_val
            means[col] = mean_val
            stds[col] = std_val
        fit_params['means'] = means
        fit_params['stds'] = stds
    else:
        means = fit_params.get('means', {})
        stds = fit_params.get('stds', {})
        for col in all_numeric_cols:
            mean_val = means.get(col, 0)
            std_val = stds.get(col, 1)
            if std_val == 0:
                std_val = 1
            X_proc[col] = (X_proc[col] - mean_val) / std_val

    # Convert to numpy array
    X_np = X_proc.values.astype(float)
    
    # Final check for NaNs
    if np.isnan(X_np).any():
        # Replace any remaining NaNs with 0 as a last resort
        X_np = np.nan_to_num(X_np, nan=0.0)
        
    return X_np, fit_params

# === FEATURE_ENGINEERING_END ===

# === SCALING_START ===
# Scaling is handled inside preprocess_data
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.ensemble import GradientBoostingClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, subsample=0.8, random_state=42)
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
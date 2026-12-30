# === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# Verify no missing values (confirmed by profile, but checking for safety)
assert data.isnull().sum().sum() == 0, "Missing values found in dataset!"

# Encode target variable 'Class' from strings ('c0', 'c1') to binary integers (0, 1)
y = data['Class'].map({'c0': 0, 'c1': 1})

# Define X
data = data.drop(columns=['Class'], errors='ignore')
X = data

# MANDATORY DROP RULE: Drop specified low-variance features
features_to_drop = ['V4', 'V6', 'V19', 'V20', 'V21', 'V24', 'V25', 'V26', 'V29', 'V32', 'V40', 'V41']
X = X.drop(columns=features_to_drop, errors='ignore')

# Identify columns FROM THE REDUCED X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# === FEATURE ENGINEERING: QSAR Biodegradation Domain Knowledge ===
# Based on QSAR literature, biodegradation ease is often negatively correlated with:
# 1. Molecular complexity/size (V8, V15, V39)
# 2. Hydrophobicity (V17, V18, V22 often correlate with logP or similar)
# 3. Polarity/H-bonding capacity (V12, V28, V31)

# 1. Molecular Complexity Ratio: V8 (often Topological Index) vs V15 (often Molecular Weight or Volume).
# High complexity usually hinders enzymatic attack.
X['ratio_complexity_size'] = X['V8'] / (X['V15'] + 1e-6)

# 2. Hydrophobicity vs Polarity Interaction: 
# V17/V18 are close to 1.0 (possibly normalized descriptors like logP or polar surface area ratios).
# V12 is negative/positive (possibly dipole or partial charges).
# Interaction: Hydrophobic compounds with low polarity are harder to biodegrade.
X['hydrophobic_polarity_inter'] = X['V17'] * X['V12']

# 3. Structural Rigidity/Flexibility Proxy: 
# V3 (double bonds?) and V5 (rings?) are sparse but indicate structural constraints.
# Stiff molecules (high ring count/double bonds) are often less biodegradable.
# Since V5 has max 36, it's a strong indicator. V3 max 12.
# Sum of structural constraints:
X['structural_constraints_score'] = X['V3'] + 0.5 * X['V5']

# 4. Electronic Effects: 
# V28 is a small negative/positive value (possibly electron density or charge).
# V31 is larger (possibly dipole moment or polarizability).
# Ratio of electronic distribution:
X['electronic_ratio'] = X['V31'] / (X['V28'].abs() + 1e-6)

# 5. Size-Weighted Hydrophobicity:
# V39 is large (max 14.7), V15 is medium (max 12.5).
# V17 is a ratio-like descriptor.
# Combined size and hydrophobicity:
X['size_hydrophobicity'] = X['V39'] * X['V17']

# 6. Binary Threshold for High Complexity:
# V8 median is 37.5. Molecules significantly above median complexity are likely harder to degrade.
# Use a fixed threshold based on the dataset median (37.5) as a binary flag.
X['is_high_complexity'] = (X['V8'] > 45).astype(int)  # 45 is approx 75th percentile based on max 60.7

# 7. Binary Threshold for Hydrophobicity:
# V17 median is 1.003. Values significantly above 1.0 indicate higher hydrophobicity.
X['is_hydrophobic'] = (X['V17'] > 1.1).astype(int)

# 8. Interaction: Complexity and Hydrophobicity
# The combination of large, hydrophobic molecules is a strong negative predictor for biodegradability.
X['complex_hydrophobic_inter'] = X['is_high_complexity'] * X['is_hydrophobic']

# 9. Polarizability vs Size:
# V31 (max 17.5) vs V15 (max 12.5).
X['polarizability_size_ratio'] = X['V31'] / (X['V15'] + 1e-6)

# 10. Electronic Charge Distribution:
# V12 (max 4.7, min -5.2) and V28 (max 0.9, min -1.1).
# Difference in electronic descriptors:
X['electronic_diff'] = X['V12'] - X['V28']

# Ensure no NaNs introduced by divisions
X.replace([np.inf, -np.inf], np.nan, inplace=True)
X.fillna(0, inplace=True)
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
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier, StackingClassifier
from sklearn.svm import SVC
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
smote = SMOTE(random_state=42)
scaler = StandardScaler()

lr = LogisticRegression(max_iter=1000, C=1.0, solver='lbfgs', random_state=42, class_weight='balanced')
et = ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1)
svc = SVC(kernel='rbf', probability=True, random_state=42, class_weight='balanced', cache_size=200)

voting_clf = VotingClassifier(
    estimators=[
        ('lr', lr),
        ('et', et),
        ('svc', svc)
    ],
    voting='soft',
    n_jobs=-1
)

model = Pipeline([
    ('smote', smote),
    ('scaler', scaler),
    ('classifier', voting_clf)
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
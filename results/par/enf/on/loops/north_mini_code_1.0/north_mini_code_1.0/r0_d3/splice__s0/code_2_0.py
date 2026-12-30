from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from scipy.stats import loguniform, randint
import random
import numpy as np
import pandas as pd
import json
import sys
from sklearn.preprocessing import OneHotEncoder, TargetEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
# Load the dataset assuming the file is named data.csv in the working directory
try:
    data = pd.read_csv('data.csv')
except Exception as e:
    sys.stderr.write(f'Error loading data: {e}\\n')
    sys.exit(1)
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# === FEATURE_ENGINEERING_START ===
# Define target and features
y = data['Class']
X = data.drop(columns=['Class'])

# Drop metadata columns if present (StudyID, Age.3.categories, etc.)
X = X.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')

# Replace low-frequency symbols (D, N, S) with 'Other' across all categorical columns
low_freq_symbols = {'D', 'N', 'S'}
for col in X.columns:
    if X[col].dtype == object:
        X[col] = X[col].replace(low_freq_symbols, 'Other')

# Columns to drop as per requirement (fixed threshold based on domain knowledge)
drop_cols = ['attribute_60', 'attribute_59']
X = X.drop(columns=drop_cols, errors='ignore')

# ----------------------------------------------------------------------
# DERIVED FEATURES (row‑wise, domain‑driven)
# ----------------------------------------------------------------------
# 1. GC content over a 3‑nt sliding window – biologically linked to splice sites
X['gc_win3'] = (X['attribute_1'].eq('G') | X['attribute_1'].eq('C')).astype(int) + \
               (X['attribute_2'].eq('G') | X['attribute_2'].eq('C')).astype(int) + \
               (X['attribute_3'].eq('G') | X['attribute_3'].eq('C')).astype(int)
# 2. AT‑rich 5‑mer window (positions 4‑5) – complements GC content
X['at_win5'] = (X['attribute_4'].eq('A') | X['attribute_4'].eq('T')).astype(int) + \
               (X['attribute_5'].eq('A') | X['attribute_5'].eq('T')).astype(int) + \
               (X['attribute_6'].eq('A') | X['attribute_6'].eq('T')).astype(int) + \
               (X['attribute_7'].eq('A') | X['attribute_7'].eq('T')).astype(int) + \
               (X['attribute_8'].eq('A') | X['attribute_8'].eq('T')).astype(int)
# 3. Ratio GC‑rich window / AT‑rich window – captures imbalance
X['gc_at_ratio'] = X['gc_win3'] / (X['at_win5'] + 1e-6)
# 4. Minor allele frequency proxy – for each nucleotide, count occurrences of 'T' vs others in a short window
X['t_content'] = (X['attribute_9'].eq('T')).astype(int) + (X['attribute_10'].eq('T')).astype(int) + (X['attribute_11'].eq('T')).astype(int)
# 5. Binary indicator for presence of any 'N' (originally low‑freq, now 'Other')
X['has_n'] = (X['attribute_12'] == 'Other').astype(int)
# 6. Cumulative GC content up to position 20 – longer‑range composition
X['cum_gc_20'] = X[[f'attribute_{i}' for i in range(1, 21)]].apply(lambda row: sum((row == 'G') | (row == 'C')), axis=1)
# 7. Difference between GC and AT counts in the first 10 positions – local bias
X['gc_minus_at_10'] = X['cum_gc_20'] - X[[f'attribute_{i}' for i in range(1, 11)]].apply(lambda row: sum((row == 'A') | (row == 'T')), axis=1)
# 8. 3‑nt dinucleotide pattern hash – compact representation of short motifs
X['dinuc_hash'] = X.apply(lambda row: hash(row['attribute_1'] + row['attribute_2'] + row['attribute_3']) % 1000, axis=1)
# 9. Presence of rare codon start pattern (ATG) at positions 7‑8
X['atg_pos7_8'] = ((X['attribute_7'] == 'A') & (X['attribute_8'] == 'T')).astype(int)
# 10. Shannon entropy proxy for the first 5 nt – measures sequence variability
probs = X[[f'attribute_{i}' for i in range(1, 6)]].apply(lambda row: row.value_counts(normalize=True).values, axis=1)
X['entropy_5'] = probs.apply(lambda p: -np.sum(p * np.log(p + 1e-9)) if len(p) > 0 else 0)
# 11. Count of transitions vs transversions in window 13‑16 (purine‑pyrimidine changes)
X['transitions_13_16'] = ((X['attribute_13'].isin(['A','G']) & X['attribute_14'].isin(['C','T'])) |
                           (X['attribute_13'].isin(['C','T']) & X['attribute_14'].isin(['A','G']))).sum(axis=1)
# 12. Binary flag for any non‑standard base (Other) in the whole sequence
X['any_other'] = (X[[c for c in X.columns if X[c].dtype == object]].eq('Other').any(axis=1)).astype(int)
# 13. Length‑normalized GC for window 21‑22
X['gc_norm_21_22'] = (X['attribute_21'].eq('G') | X['attribute_21'].eq('C')).astype(int) + (X['attribute_22'].eq('G') | X['attribute_22'].eq('C')).astype(int)
# 14. Ratio of purines to pyrimidines across the first 30 attributes
X['purine_purine_ratio_30'] = X[[f'attribute_{i}' for i in range(1, 31)]].apply(lambda row: sum(row.isin(['A','G'])) / (sum(row.isin(['C','T'])) + 1e-6), axis=1)
# 15. Simple motif match: consecutive ‘C’ at positions 33‑34
X['c_c_33_34'] = ((X['attribute_33'] == 'C') & (X['attribute_34'] == 'C')).astype(int)

# ----------------------------------------------------------------------
# COLUMN TYPE IDENTIFICATION FOR TRANSFORMERS
# ----------------------------------------------------------------------
# After adding derived features, re‑identify column types
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Low‑cardinality original columns (attribute_1‑19, attribute_33‑38) – keep for OneHot
low_cardinality = []
for i in range(1, 20):
    col = f'attribute_{i}'
    if col in X.columns:
        low_cardinality.append(col)
for i in range(33, 39):
    col = f'attribute_{i}'
    if col in X.columns:
        low_cardinality.append(col)

# High‑cardinality original columns (attribute_28‑30, attribute_52‑59) – use TargetEncoder
# (attribute_60, attribute_59 already dropped earlier)
high_cardinality = []
for i in range(28, 31):
    col = f'attribute_{i}'
    if col in X.columns:
        high_cardinality.append(col)
for i in range(52, 60):
    col = f'attribute_{i}'
    if col in X.columns:
        high_cardinality.append(col)

# Ensure categorical_cols includes all remaining categorical columns (including derived ones if any)
# Build ColumnTransformer: OneHot for low_cardinality, TargetEncoder for high_cardinality, SimpleImputer for numeric
preprocessor = ColumnTransformer(
    transformers=[
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False), low_cardinality),
        ('target', TargetEncoder(target_type='continuous', smooth='auto'), high_cardinality),
        ('num', SimpleImputer(strategy='constant'), numerical_cols),
    ],
    remainder='drop'
)
# === FEATURE_ENGINEERING_END ===
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling will be applied only to target‑encoded columns via a separate pipeline step inside the model.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Build the base pipeline (same preprocessing as before)
base = SkPipeline(steps=[
    ('preprocessor', preprocessor),
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(max_iter=1000, solver='lbfgs', class_weight='balanced', random_state=42))
])

# Define hyperparameter search space for LogisticRegression (tune at most 3 parameters)
param_dist = {
    'classifier__C': loguniform(1e-3, 1e3),
    'classifier__solver': ['lbfgs', 'liblinear', 'saga'],
    'classifier__max_iter': randint(500, 2000)
}

# Instantiate RandomizedSearchCV
model = RandomizedSearchCV(
    base,
    param_distributions=param_dist,
    n_iter=20,
    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
    scoring='accuracy',
    random_state=RANDOM_SEED,
    n_jobs=-1,
    refit=True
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
if len(y) != 2553 or _guard_counts != [603, 626, 1324]:
    raise RuntimeError(
        "ZMIANA ZADANIA: po wczytaniu danych jest " + str(len(y)) + " wierszy i liczności klas "
        + str(_guard_counts) + ", a dane wejściowe mają 2553 wierszy i liczności [603, 626, 1324]. "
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

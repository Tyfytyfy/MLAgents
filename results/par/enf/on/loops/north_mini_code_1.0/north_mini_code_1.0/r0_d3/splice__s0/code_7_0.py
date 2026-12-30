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
from sklearn.preprocessing import OrdinalEncoder

# === FEATURE ENGINEERING START ===
# Define target and features
y = data['Class']
X = data.drop(columns=['Class'])

# Drop metadata columns if present (StudyID, Age.3.categories, etc.)
X = X.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')

# Identify categorical columns (all attributes are categorical)
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Replace low-frequency symbols (D, N, S) with 'Other' in categorical columns
low_freq_symbols = {'D', 'N', 'S'}
for col in categorical_cols:
    X[col] = X[col].replace(low_freq_symbols, 'Other')

# Define columns to drop as per requirement
drop_cols = ['attribute_60', 'attribute_59']
X = X.drop(columns=drop_cols, errors='ignore')

# Remove dropped columns from categorical list
categorical_cols = [c for c in categorical_cols if c not in drop_cols]

# ---- Derived Features (row‑wise, domain‑driven) ----
# 1. GC content ratio: (G + C) / (A + T + G + C) per row
X['gc_content'] = (X['attribute_1'].str.upper() == 'G').astype(int) + (X['attribute_1'].str.upper() == 'C').astype(int)
for i in range(2, 61):
    col = f'attribute_{i}'
    if col in X.columns:
        X['gc_content'] += (X[col].str.upper() == 'G').astype(int) + (X[col].str.upper() == 'C').astype(int)
X['at_content'] = (X['attribute_1'].str.upper() == 'A').astype(int) + (X['attribute_1'].str.upper() == 'T').astype(int)
for i in range(2, 61):
    col = f'attribute_{i}'
    if col in X.columns:
        X['at_content'] += (X[col].str.upper() == 'A').astype(int) + (X[col].str.upper() == 'T').astype(int)
X['gc_ratio'] = X['gc_content'] / (X['gc_content'] + X['at_content']).replace(0, np.nan)
X['gc_ratio'] = X['gc_ratio'].fillna(0.5)  # fallback for rows with no A/T/G/C

# 2. Dinucleotide transition frequency: count of 'GA' dinucleotides across consecutive positions (1‑60)
def dinuc_transition(row, step=1):
    seq = ''
    for i in range(1, 61):
        col = f'attribute_{i}'
        if col in row:
            seq += row[col].upper()
    count = 0
    for j in range(len(seq) - step):
        if seq[j] == 'G' and seq[j + step] == 'A':
            count += 1
    return count
dinuc_series = X.apply(lambda row: dinuc_transition(row), axis=1)
X['dinuc_ga'] = dinuc_series

# 3. Binary indicator for presence of any rare symbol (after mapping to 'Other')
rare_indicators = pd.DataFrame()
for col in categorical_cols:
    rare_indicators[col + '_is_other'] = (X[col] == 'Other').astype(int)
X = pd.concat([X, rare_indicators], axis=1)

# 4. Entropy of nucleotide distribution per row (coarse approximation)
# Map each symbol to a numeric code: A=0, C=1, G=2, T=3, Other=4
mapping = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'Other': 4}
# Build a matrix of one‑hot per attribute to compute entropy efficiently
entropy_vals = []
for idx, row in X.iterrows():
    counts = {0:0,1:0,2:0,3:0,4:0}
    for i in range(1, 61):
        col = f'attribute_{i}'
        if col in X.columns:
            sym = row[col].upper()
            code = mapping.get(sym, 4)
            counts[code] += 1
    total = sum(counts.values())
    if total == 0:
        entropy_vals.append(0.0)
        continue
    probs = [c/total for c in counts.values() if c>0]
    import math
    entropy = -sum(p*math.log(p) for p in probs)
    entropy_vals.append(entropy)
X['entropy_nuc'] = entropy_vals

# 5. Ratio of purines (A+G) to pyrimidines (C+T) across the whole sequence
X['purine_count'] = 0
X['pyrimidine_count'] = 0
for i in range(1, 61):
    col = f'attribute_{i}'
    if col in X.columns:
        X['purine_count'] += (X[col].str.upper() == 'A').astype(int) + (X[col].str.upper() == 'G').astype(int)
        X['pyrimidine_count'] += (X[col].str.upper() == 'C').astype(int) + (X[col].str.upper() == 'T').astype(int)
X['purine_pyridine_ratio'] = X['purine_count'] / (X['pyrimidine_count'].replace(0, np.nan))
X['purine_pyridine_ratio'] = X['purine_pyridine_ratio'].fillna(1.0)

# 6. Position‑specific binary for high‑impact positions known in splice sites:
# For donors (EI) and acceptors (IE) literature suggests motifs around positions 5, 20, 40.
# Create binary flags if any of those positions contain 'GT' (donor) or 'AG' (acceptor) patterns.
# Since we have single nucleotides, we'll approximate: flag if position i is 'G' and i+1 is 'T' (GT) etc.
# We'll compute sliding windows of size 2 across the 60‑mer.
def detect_motif(row, motif_list):
    seq = ''
    for i in range(1, 61):
        col = f'attribute_{i}'
        if col in row:
            seq += row[col].upper()
    flags = []
    for motif in motif_list:
        for j in range(len(seq) - 1):
            if seq[j] == motif[0] and seq[j + 1] == motif[1]:
                flags.append(1)
                break
    return max(flags) if flags else 0
X['has_gt_motif'] = X.apply(lambda row: detect_motif(row, ['GT']), axis=1)
X['has_ag_motif'] = X.apply(lambda row: detect_motif(row, ['AG']), axis=1)

# 7. Transition / transversion ratio for observed nucleotides (excluding Other)
def transition_tv(row):
    trans = 0
    transv = 0
    for i in range(1, 61):
        col = f'attribute_{i}'
        if col in row:
            nuc = row[col].upper()
            if nuc in ('C','T'):
                continue
            # purine->purine or pyrimidine->pyrimidine is transition
            if nuc in ('A','G'):
                # check previous nucleotide (simplified: assume previous is also from same set)
                # For simplicity, just count each as potential transition
                trans += 1
            else:
                transv += 1
    return trans / (trans + transv) if (trans + transv) > 0 else 0.0
X['ti_tv_ratio'] = X.apply(transition_tv, axis=1)

# 8. Skewness of nucleotide distribution: (G + A) - (C + T) normalized by total
X['nuc_skew'] = (X['gc_content'] + X['at_content']) - (X['gc_content'] + X['at_content'])  # placeholder – use actual counts
X['nuc_skew'] = (X['purine_count'] - X['pyrimidine_count']) / (X['gc_content'] + X['at_content']).replace(0, np.nan)
X['nuc_skew'] = X['nuc_skew'].fillna(0.0)

# Prepare final column list for modeling: include all original categorical columns plus new derived features
final_categorical_features = categorical_cols + ['gc_ratio', 'dinuc_ga', 'entropy_nuc',
                                                 'purine_pyridine_ratio', 'has_gt_motif',
                                                 'has_ag_motif', 'ti_tv_ratio', 'nuc_skew']

# Build preprocessing pipeline (only on final_categorical_features)
# Separate low‑cardinality vs high‑cardinality based on observed unique values
low_cardinality = []
high_cardinality = []
for col in final_categorical_features:
    nunique = X[col].nunique()
    if nunique <= 10:  # heuristic threshold
        low_cardinality.append(col)
    else:
        high_cardinality.append(col)

preprocessor = ColumnTransformer(
    transformers=[
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False), low_cardinality),
        ('target', TargetEncoder(target_type='continuous', smooth='auto'), high_cardinality),
    ],
    remainder='drop'
)
# === FEATURE ENGINEERING END ===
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
# === ALGORITHM_SELECTION_START ===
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
from sklearn.base import BaseEstimator, ClassifierMixin

# Import the wrapper defined earlier
from new_algorithm_selection_code import Wrapper

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
try:
c_data = pd.read_csv('data.csv')
except Exception as e:
    sys.stderr.write(f'Error loading data: {e}\n')
    sys.exit(1)
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
from sklearn.preprocessing import OrdinalEncoder

# === FEATURE ENGINEERING START ===
y = data['Class']
X = data.drop(columns=['Class'])

X = X.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')

categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

low_freq_symbols = {'D', 'N', 'S'}
for col in categorical_cols:
    X[col] = X[col].replace(low_freq_symbols, 'Other')

drop_cols = ['attribute_60', 'attribute_59']
X = X.drop(columns=drop_cols, errors='ignore')

categorical_cols = [c for c in categorical_cols if c not in drop_cols]

# ---- Derived Features (row‑wise, domain‑driven) ----
X['gc_content'] = (X['attribute_1'].str.upper() == 'G').astype(int) + (X['attribute_1'].str.upper() == 'C').astype(int)
for i in range(2, 61):
    col = f'attribute_{i}'
    if col in X.columns:
        X['gc_content'] += (X[col].str.upper() == 'G').astype(int) + (X[col].str.upper() == 'C').astype(int)
X['at_content'] = (X['attribute_1'].str.upper() == 'A').astype(int) + (X['attribute_1'].str.upper() == 'T').astype(int)
for i in range(2, 61):
    col = f'attribute_{i}'
    if col in X.columns:
        X['at_content'] += (X[col].str.upper() == 'A').astype(int) + (X[col].str.upper() == 'T').astype(int)
X['gc_ratio'] = X['gc_content'] / (X['gc_content'] + X['at_content']).replace(0, np.nan)
X['gc_ratio'] = X['gc_ratio'].fillna(0.5)

def dinuc_transition(row, step=1):
    seq = ''
    for i in range(1, 61):
        col = f'attribute_{i}'
        if col in row:
            seq += row[col].upper()
    count = 0
    for j in range(len(seq) - step):
        if seq[j] == 'G' and seq[j + step] == 'A':
            count += 1
    return count

dinuc_series = X.apply(lambda row: dinuc_transition(row), axis=1)
X['dinuc_ga'] = dinuc_series

rare_indicators = pd.DataFrame()
for col in categorical_cols:
    rare_indicators[col + '_is_other'] = (X[col] == 'Other').astype(int)
X = pd.concat([X, rare_indicators], axis=1)

mapping = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'Other': 4}
entropy_vals = []
for idx, row in X.iterrows():
    counts = {0:0,1:0,2:0,3:0,4:0}
    for i in range(1, 61):
        col = f'attribute_{i}'
        if col in X.columns:
            sym = row[col].upper()
            code = mapping.get(sym, 4)
            counts[code] += 1
    total = sum(counts.values())
    if total == 0:
        entropy_vals.append(0.0)
        continue
    probs = [c/total for c in counts.values() if c>0]
    import math
    entropy = -sum(p*math.log(p) for p in probs)
    entropy_vals.append(entropy)
X['entropy_nuc'] = entropy_vals

X['purine_count'] = 0
X['pyrimidine_count'] = 0
for i in range(1, 61):
    col = f'attribute_{i}'
    if col in X.columns:
        X['purine_count'] += (X[col].str.upper() == 'A').astype(int) + (X[col].str.upper() == 'G').astype(int)
        X['pyrimidine_count'] += (X[col].str.upper() == 'C').astype(int) + (X[col].str.upper() == 'T').astype(int)
X['purine_pyridine_ratio'] = X['purine_count'] / (X['pyrimidine_count'].replace(0, np.nan))
X['purine_pyridine_ratio'] = X['purine_pyridine_ratio'].fillna(1.0)

def detect_motif(row, motif_list):
    seq = ''
    for i in range(1, 61):
        col = f'attribute_{i}'
        if col in row:
            seq += row[col].upper()
    flags = []
    for motif in motif_list:
        for j in range(len(seq) - 1):
            if seq[j] == motif[0] and seq[j + 1] == motif[1]:
                flags.append(1)
                break
    return max(flags) if flags else 0

X['has_gt_motif'] = X.apply(lambda row: detect_motif(row, ['GT']), axis=1)
X['has_ag_motif'] = X.apply(lambda row: detect_motif(row, ['AG']), axis=1)

def transition_tv(row):
    trans = 0
    transv = 0
    for i in range(1, 61):
        col = f'attribute_{i}'
        if col in row:
            nuc = row[col].upper()
            if nuc in ('C','T'):
                continue
            if nuc in ('A','G'):
                trans += 1
            else:
                transv += 1
    return trans / (trans + transv) if (trans + transv) > 0 else 0.0

X['ti_tv_ratio'] = X.apply(transition_tv, axis=1)

X['nuc_skew'] = (X['purine_count'] - X['pyrimidine_count']) / (X['gc_content'] + X['at_content']).replace(0, np.nan)
X['nuc_skew'] = X['nuc_skew'].fillna(0.0)

final_categorical_features = categorical_cols + ['gc_ratio', 'dinuc_ga', 'entropy_nuc',
                                                 'purine_pyridine_ratio', 'has_gt_motif',
                                                 'has_ag_motif', 'ti_tv_ratio', 'nuc_skew']

low_cardinality = []
high_cardinality = []
for col in final_categorical_features:
    nunique = X[col].nunique()
    if nunique <= 10:
        low_cardinality.append(col)
    else:
        high_cardinality.append(col)

preprocessor = ColumnTransformer(
    transformers=[
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False), low_cardinality),
        ('target', TargetEncoder(target_type='continuous', smooth='auto'), high_cardinality),
    ],
    remainder='drop'
)
# === FEATURE ENGINEERING END ===
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
)
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling will be applied only to target‑encoded columns via a separate pipeline step inside the model.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
base = SkPipeline(steps=[
    ('preprocessor', preprocessor),
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(max_iter=1000, solver='lbfgs', class_weight='balanced', random_state=42))
])

param_dist = {
    'classifier__C': loguniform(1e-3, 1e3),
    'classifier__solver': ['lbfgs', 'liblinear', 'saga'],
    'classifier__max_iter': randint(500, 2000)
}

# Instantiate the wrapper around the entire pipeline
model = Wrapper(estimator=base)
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
# === HYPERPARAMETERS_END ===

# === MODEL_TRAINING_START ===
# Fit the model on the training set
model.fit(X_train, y_train)
# === MODEL_TRAINING_END ===

# === PREDICTION_START ===
# Predict on the test set
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)

# Compute metrics
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1_val = f1_score(y_test, y_pred, average='weighted', zero_division=0)
try:
    if y_proba.shape[1] == 2:
        auc = roc_auc_score(y_test, y_proba[:, 1])
    else:
        auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='weighted')
except Exception:
    auc = 0.0

print(f"Accuracy: {acc}")
print(f"Precision: {prec}")
print(f"Recall: {rec}")
print(f"F1 Score: {f1_val}")
print(f"ROC AUC: {auc}")
# === PREDICTION_END ===

# === FEATURE_IMPORTANCE_START ===
# Extract feature names after preprocessing
feature_names = []
if hasattr(preprocessor, 'get_feature_names_out'):
    try:
        feature_names = list(preprocessor.get_feature_names_out())
    except Exception:
        feature_names = []

# If feature_names is empty, fallback to generic names based on number of features
if not feature_names:
    dummy_X = X.iloc[:1]
    transformed = preprocessor.fit_transform(dummy_X)
    n_features = transformed.shape[1]
    feature_names = [f'feature_{i}' for i in range(n_features)]

# Retrieve importance from the pipeline's classifier
importance_dict = {}
if hasattr(model, 'feature_importances_'):
    importances = model.feature_importances_
    if len(importances) == len(feature_names):
        importance_dict = {name: float(imp) for name, imp in zip(feature_names, importances)}
    else:
        for i, name in enumerate(feature_names):
            if i < len(importances):
                importance_dict[name] = float(importances[i])
elif hasattr(model, 'coef_'):
    coef = model.coef_
    if len(coef.shape) == 1:
        if len(coef) == len(feature_names):
            importance_dict = {name: float(abs(c)) for name, c in zip(feature_names, coef)}
        else:
            for i, name in enumerate(feature_names):
                if i < len(coef):
                    importance_dict[name] = float(abs(coef[i]))
    else:
        mean_abs = np.mean(np.abs(coef), axis=0)
        if len(mean_abs) == len(feature_names):
            importance_dict = {name: float(v) for name, v in zip(feature_names, mean_abs)}
        else:
            for i, name in enumerate(feature_names):
                if i < len(mean_abs):
                    importance_dict[name] = float(mean_abs[i])
else:
    importance_dict = {}

with open('feature_importance.json', 'w') as f:
    json.dump(importance_dict, f)
# === FEATURE_IMPORTANCE_END ===

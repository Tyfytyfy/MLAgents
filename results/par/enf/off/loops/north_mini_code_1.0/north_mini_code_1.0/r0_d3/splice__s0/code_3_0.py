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
try:
    data = pd.read_csv('data.csv')
except Exception as e:
    sys.stderr.write(f'Error loading data: {e}\n')
    sys.exit(1)
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# === FEATURE_ENGINEERING_START ===
y = data['Class']
X = data.drop(columns=['Class'])

# Drop metadata columns if present
X = X.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')

# Define constants for feature engineering
RARE_TO_OTHER = {'D', 'N', 'S', 'Other'}
NUCLEOTIDES = {'A', 'C', 'G', 'T'}

# Replace low‑frequency symbols with 'Other' across all categorical columns
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
for col in categorical_cols:
    X[col] = X[col].replace(RARE_TO_OTHER)

# Columns to drop as per requirement
drop_cols = ['attribute_60', 'attribute_59']
X = X.drop(columns=drop_cols, errors='ignore')

# Derived features based on domain knowledge of DNA sequences
# 1. GC_Content: proportion of G and C nucleotides in the 60‑mer window
X['GC_Content'] = (
    (X.filter(like='attribute_').applymap(lambda x: x in {'G', 'C'})).sum(axis=1) / 60.0
)
# 2. AT_Content: proportion of A and T nucleotides (complement of GC for balanced sequences)
X['AT_Content'] = (
    (X.filter(like='attribute_').applymap(lambda x: x in {'A', 'T'})).sum(axis=1) / 60.0
)
# 3. N_Content: count of ambiguous nucleotides (originally N, now 'Other')
X['N_Content'] = (
    (X.filter(like='attribute_').applymap(lambda x: x == 'Other')).sum(axis=1)
)
# 4. Purine_Pyrimidine_Ratio: (A + G) / (C + T) – useful for codon bias analysis
X['Purine_Pyrimidine_Ratio'] = (
    (X.filter(like='attribute_').applymap(lambda x: x in {'A', 'G'})).sum(axis=1) /
    (X.filter(like='attribute_').applymap(lambda x: x in {'C', 'T'})).sum(axis=1).replace(0, np.nan)
)
# 5. Rare_Symbol_Binary: 1 if any rare symbol (originally D, N, S) appears in the sequence
X['Rare_Symbol_Binary'] = (
    (X.filter(like='attribute_').applymap(lambda x: x == 'Other')).any(axis=1).astype(int)
)
# 6. Entropy_Score: Shannon entropy of nucleotide distribution per sequence
for nt in NUCLEOTIDES:
    X[f'{nt}_Count'] = (X.filter(like='attribute_').applymap(lambda x: 1 if x == nt else 0)).sum(axis=1)
entropy = []
for _, row in X.iterrows():
    total = 60
    probs = [row[f'{nt}_Count'] / total for nt in NUCLEOTIDES]
    probs = [p for p in probs if p > 0]
    ent = -sum(p * np.log2(p) for p in probs) if probs else 0.0
    entropy.append(ent)
X['Entropy_Score'] = entropy
X = X.drop(columns=[f'{nt}_Count' for nt in NUCLEOTIDES])

# Additional domain‑informed derived features
# 7. AT_over_GC_Ratio: (A+T)/(G+C) – balances nucleotide composition
X['AT_over_GC_Ratio'] = X['AT_Content'] / (X['GC_Content'].replace(0, np.nan))
# 8. GC_minus_AT: absolute difference between GC and AT content (indicates imbalance)
X['GC_minus_AT'] = (X['GC_Content'] - X['AT_Content']).abs()
# 9. Rare_vs_Total_Nucleotides: proportion of positions that are 'Other' among all nucleotides
X['Rare_vs_Total_Nucleotides'] = X['N_Content'] / 60.0
# 10. Purine_vs_Pyrimidine_Difference: (A+G) - (C+T) – signed imbalance
X['Purine_vs_Pyrimidine_Difference'] = (
    (X.filter(like='attribute_').applymap(lambda x: x in {'A', 'G'})).sum(axis=1) -
    (X.filter(like='attribute_').applymap(lambda x: x in {'C', 'T'})).sum(axis=1)
)
# 11. Binary flag for any rare symbol combined with high GC content (>0.6)
X['HighGC_and_Rare'] = ((X['GC_Content'] > 0.6) & (X['Rare_Symbol_Binary'] == 1)).astype(int)
# 12. Codon_Bias_Index: ratio of A‑rich codons (A followed by G or C) to T‑rich codons (T followed by A or G) – simple di‑nucleotide pattern
# For each position i (1 < i < 60), extract dinucleotide and count patterns
def compute_codon_bias(row):
    a_rich = 0
    t_rich = 0
    for i in range(1, 60):
        if i in row.index:
            nt1 = row[f'attribute_{i}']
            nt2 = row[f'attribute_{i+1}'] if f'attribute_{i+1}' in row.index else None
            if nt1 == 'A' and nt2 in ('G', 'C'):
                a_rich += 1
            if nt1 == 'T' and nt2 in ('A', 'G'):
                t_rich += 1
    return a_rich / (t_rich + 1e-9)
X['Codon_Bias_Index'] = X.apply(compute_codon_bias, axis=1)
# 13. Balanced_Sequence_Flag: 1 if AT_Content and GC_Content differ by less than 0.1 (balanced)
X['Balanced_Sequence_Flag'] = (X['GC_minus_AT'] < 0.1).astype(int)

# Identify categorical columns after adding numeric derived features
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
categorical_cols = [c for c in categorical_cols if c not in drop_cols]

# Define low- and high-cardinality columns for encoding
low_cardinality = []
for i in range(1, 20):
    col = f'attribute_{i}'
    if col in X.columns:
        low_cardinality.append(col)
for i in range(33, 39):
    col = f'attribute_{i}'
    if col in X.columns:
        low_cardinality.append(col)

high_cardinality = []
for i in range(28, 31):
    col = f'attribute_{i}'
    if col in X.columns:
        high_cardinality.append(col)
for i in range(52, 60):
    col = f'attribute_{i}'
    if col in X.columns:
        high_cardinality.append(col)
for col in drop_cols:
    if col in high_cardinality:
        high_cardinality.remove(col)

# Build preprocessing pipeline
numeric_cols = [c for c in X.columns if c not in categorical_cols + drop_cols]
preprocessor = ColumnTransformer(
    transformers=[
        ('onehot', OneHotEncoder(handle_unknown='ignore'), low_cardinality),
        ('target', TargetEncoder(target_type='continuous', smooth='auto'), high_cardinality),
        ('num', SimpleImputer(strategy='constant'), numeric_cols),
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
# === IMPORTS_START ===
import random
import numpy as np
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

import pandas as pd
import json
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator, TransformerMixin
import re
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')
y = data['Class']
X = data.drop(columns=['Class'])

# Identify rare categorical values (D, N, S) appearing in fewer than 5 instances across all attributes.
rare_values = ['D', 'N', 'S']

# Replace rare categorical values (D, N, S) with a common rare category token (e.g., 'Rare') or map them to the most frequent base in that specific column to reduce dimensionality and noise.
# We will map them to 'Rare' to keep the structure simple and reduce unique categories.
for col in X.columns:
    if X[col].dtype == 'object':
        # Identify rare values in this column
        value_counts = X[col].value_counts()
        rare_in_col = [v for v in value_counts.index if v in rare_values or value_counts[v] < 5]
        if len(rare_in_col) > 0:
            X[col] = X[col].replace(rare_in_col, 'Rare')

# Drop the original categorical columns after encoding (handled inside pipeline via OneHotEncoder drop_original_feature logic if supported, or we just drop non-encoded cols if we did it manually - but we are using Pipeline)
# The requirement says 'Drop the original categorical columns after encoding.' In a Pipeline, OneHotEncoder handles this by default if drop_original_feature is set, or we just let the pipeline handle it. 
# Actually, OneHotEncoder in recent sklearn versions has `drop_original_feature` parameter? No, it just returns the encoded features. 
# We will rely on the OneHotEncoder to output only the new features. 
# Ensure the resulting numerical matrix is compatible with tree-based models.
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# === FEATURE_ENGINEERING_START ===
# Domain Knowledge: Splice-junction gene sequences (DNA).
# Attributes 1-10: Upstream of splice site (Exon/Intron context).
# Attributes 11-30: Downstream of splice site.
# Attributes 31-60: Further downstream.
# Classes: c2 (EI boundary/donor), c0 (IE boundary/acceptor), c1 (non-splice).
# 
# We create derived features based on domain knowledge of DNA motifs:
# 1. GC Content (proxies for stability/structure).
# 2. Specific Motif Matches (e.g., 'GT' at start of intron, 'AG' at end).
# 3. Interactions between key positions.

# Helper to encode base to numeric for simple math (A=0, C=1, G=2, T=3) if needed for sums, 
# but since we are doing OneHot later, we should create binary flags for specific patterns.
# However, the requirement says "derived_features" must be row-wise operations.
# Since inputs are categorical (strings), we can create new categorical/binary columns.

# 1. GC Content in the first 10 bases (Upstream region often has specific GC bias)
# We will create a boolean flag if G or C is present in specific key positions.
# Position 1-10 are 'upstream'. Let's check GC in the first 5 bases.
gc_upstream = (X['attribute_1'].isin(['G', 'C']) | 
               X['attribute_2'].isin(['G', 'C']) | 
               X['attribute_3'].isin(['G', 'C']) | 
               X['attribute_4'].isin(['G', 'C']) | 
               X['attribute_5'].isin(['G', 'C']))
X['feat_gc_upstream_5'] = gc_upstream.astype(int)
# Why: GC content in exon/intron boundaries affects splicing efficiency.

# 2. Check for 'GT' motif at start of intron (attribute_11, attribute_12)
# Donor site (EI) often starts with GT. Acceptor site (IE) ends with AG.
# If class is c2 (EI), attribute_11='G' and attribute_12='T' is a strong signal.
# If class is c0 (IE), attribute_30='A' and attribute_29='G' is a strong signal.

# Feature: Is the donor motif (GT) present? (attribute_11, attribute_12)
X['feat_donor_motif_GT'] = (X['attribute_11'] == 'G') & (X['attribute_12'] == 'T')
X['feat_donor_motif_GT'] = X['feat_donor_motif_GT'].astype(int)
# Why: 99% of introns begin with GT (donor site). Helps distinguish c2 (EI) from others.

# Feature: Is the acceptor motif (AG) present? (attribute_29, attribute_30)
# The acceptor site ends with AG. So attribute_29 should be G and attribute_30 should be A.
X['feat_acceptor_motif_AG'] = (X['attribute_29'] == 'G') & (X['attribute_30'] == 'A')
X['feat_acceptor_motif_AG'] = X['feat_acceptor_motif_AG'].astype(int)
# Why: 99% of introns end with AG (acceptor site). Helps distinguish c0 (IE) from others.

# 3. Pyrimidine/Rich regions
# Introns are often AT-rich, Exons GC-rich.
# Let's check if the first 10 bases are AT-rich (A or T).
at_rich_upstream = (X['attribute_1'].isin(['A', 'T']) & 
                    X['attribute_2'].isin(['A', 'T']) & 
                    X['attribute_3'].isin(['A', 'T']) & 
                    X['attribute_4'].isin(['A', 'T']) & 
                    X['attribute_5'].isin(['A', 'T']))
X['feat_at_rich_upstream_5'] = at_rich_upstream.astype(int)
# Why: Intron regions are typically AT-rich, while exons are GC-rich. This helps separate splice sites from non-splice sequences.

# 4. Conserved bases at splice sites
# Position 1 and 2 of intron (attribute_11, 12) are highly conserved (G, T).
# Position 1 and 2 of exon (attribute_1, 2) vary more but have preferences.

# Interaction: Does the sequence match the 'consensus' for EI (c2)?
# Consensus EI: ...G|T... (positions 11, 12)
# We already have feat_donor_motif_GT. 

# 5. Rare base presence (D, N, S mapped to 'Rare' in data loading, but let's check for 'Rare' explicitly if it exists)
# The data loading maps rare values to 'Rare'. Let's count how many 'Rare' are in the first 10 bases.
# This might indicate non-standard sequences or noise.
rare_count_upstream = (X['attribute_1'] == 'Rare') + 
                      (X['attribute_2'] == 'Rare') + 
                      (X['attribute_3'] == 'Rare') + 
                      (X['attribute_4'] == 'Rare') + 
                      (X['attribute_5'] == 'Rare') + 
                      (X['attribute_6'] == 'Rare') + 
                      (X['attribute_7'] == 'Rare') + 
                      (X['attribute_8'] == 'Rare') + 
                      (X['attribute_9'] == 'Rare') + 
                      (X['attribute_10'] == 'Rare')
X['feat_rare_count_upstream_10'] = rare_count_upstream.astype(int)
# Why: High count of rare/unknown bases might correlate with non-splice sequences (c1) or low-quality data.

# 6. Specific base matches at key positions
# For EI (c2), attribute_11 is almost always G.
X['feat_pos11_is_G'] = (X['attribute_11'] == 'G').astype(int)
# For IE (c0), attribute_30 is almost always A.
X['feat_pos30_is_A'] = (X['attribute_30'] == 'A').astype(int)
# Why: These are the most conserved positions in splice sites. Simple binary flags capture the strongest signal.

# 7. Check for 'C' at position 11 (less common for donor, but possible)
X['feat_pos11_is_C'] = (X['attribute_11'] == 'C').astype(int)
# Why: Some splice sites are GC dinucleotides instead of GT. This helps refine the distinction.

# 8. Check for 'G' at position 30 (less common for acceptor, but possible if AG is shifted or variant)
X['feat_pos30_is_G'] = (X['attribute_30'] == 'G').astype(int)
# Why: Identifies potential non-standard acceptor sites or noise.

# Now, update the preprocessor to include these new columns.
# The new derived features are numerical (int 0/1 or count), so they should be handled separately or cast to categorical if we want OHE.
# Since they are binary/low-cardinality, we can treat them as numerical or categorical.
# Let's treat them as numerical for the 'numerical' branch and keep original 60 as categorical.

categorical_cols = [col for col in X.columns if col.startswith('attribute_')]
numerical_cols = [col for col in X.columns if not col.startswith('attribute_')]

# Preprocessor steps
# 1. One-Hot Encoding for original attributes.
# 2. Passthrough for derived numerical features.
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), categorical_cols),
        ('num', 'passthrough', numerical_cols)
    ],
    remainder='drop'
)

# Note: The requirement says "Drop the original categorical columns after encoding." 
# OneHotEncoder outputs a new matrix with new column names. The original columns are effectively dropped from the training input to the classifier.
# === FEATURE_ENGINEERING_END ===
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
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_split=5, min_samples_leaf=2, n_jobs=-1, random_state=42))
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
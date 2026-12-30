import random
import numpy as np
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === IMPORTS_START ===
import pandas as pd
import numpy as np
import json
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
# === IMPORTS_END ===

# === DATA_LOADING_START ===
# Load the dataset
data = pd.read_csv('data.csv')

# Define target and features
y = data['Class']
X = data.drop(columns=['Class'])

# Drop any potential metadata columns that might exist, ensuring safety with errors='ignore'
X = X.drop(columns=['StudyID', 'Age.3.categories', 'ID', 'id', 'index', 'Index', 'Unnamed: 0'], errors='ignore')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Identify categorical columns
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Map rare values to 'Rare' to reduce noise
if categorical_cols:
    for col in categorical_cols:
        X[col] = X[col].replace(['D', 'N', 'S'], 'Rare')

# --- DERIVED FEATURES BASED ON DOMAIN KNOWLEDGE ---
# The dataset represents DNA sequences for splice-junction recognition.
# Classes: c0 (non-splice), c1 (EI/donor), c2 (IE/acceptor).
# Biological context:
# - Donor sites (c1) typically have 'GU' (or 'GT' in some representations) at positions 3-4 (attributes 2-3 usually, or 3-4 depending on indexing). Here attributes are 1-indexed in description but 0-indexed in code? 
# - Description says: attribute_1 is 'n' (class indicator?) - NO, wait. Description says "1 One of {n ei ie}" but the target is 'Class' with c0,c1,c2. 
# - Let's look at the column names: attribute_1 to attribute_60.
# - Standard Splice Junction datasets (like Genbank 64.1) usually have 60 nucleotides: 30 upstream, 30 downstream.
# - Positions -3 to -1 (upstream) and +1 to +3 (downstream) are critical.
# - In a 60-length sequence centered on the junction:
#   - If index 0 is -30, index 29 is -1, index 30 is +1, index 59 is +30.
#   - Donor (EI) consensus: ...AG|GTA... -> Pos -1 (A), 0 (G), +1 (G), +2 (T/A), +3 (A).
#   - Acceptor (IE) consensus: ...CAG|... -> Pos -3 (C), -2 (A), -1 (G).
# 
# Mapping to attribute columns (assuming 0-indexed attribute_1 is pos -30, attribute_30 is pos -1, attribute_31 is pos +1):
# attribute_30: pos -1
# attribute_31: pos +1
# attribute_32: pos +2
# attribute_29: pos -2
# attribute_28: pos -3

# 1. Donor Site Signature (c1): Positions -1, 0, +1, +2, +3
#    Consensus: A at -1, G at 0, G at +1, T/A at +2, A at +3.
#    Let's check specific attributes. In standard 60-nt splice datasets:
#    - attribute_30 is often pos -1.
#    - attribute_31 is pos +1.
#    
# Feature: Interaction of critical bases for Donor (c1).
# If attribute_30 is 'A' and attribute_31 is 'G', it strongly suggests Donor.
# We create a binary feature indicating this specific combination.
# Note: We must use exact column names. attribute_1...attribute_60.

# Feature 1: Donor Core Match (A at -1, G at +1)
# This captures the invariant 'AG' or 'GT' motif at the splice site.
# Assuming attribute_30 is -1 and attribute_31 is +1.
# Why: 'A' at -1 and 'G' at +1 are highly conserved in EI sites.
X['donor_core_match'] = ((X['attribute_30'] == 'A') & (X['attribute_31'] == 'G')).astype(int)

# Feature 2: Acceptor Core Match (C at -3, A at -2, G at -1)
# Assuming attribute_28 is -3, attribute_29 is -2, attribute_30 is -1.
# Consensus for IE sites often includes 'CAG' immediately upstream.
# Why: 'CAG' is a strong signature for intron/exon boundaries.
X['acceptor_core_match'] = ((X['attribute_28'] == 'C') & (X['attribute_29'] == 'A') & (X['attribute_30'] == 'G')).astype(int)

# Feature 3: GC Content Proxy for Local Region
# High GC content in the immediate vicinity can indicate splice sites vs non-splice.
# We calculate the count of G or C in the critical 10 bases around the junction (attrs 26-35 approx).
# This is a row-wise sum of binary indicators.
# Columns: attribute_26 to attribute_35 (10 features)
gc_cols = [f'attribute_{i}' for i in range(26, 36)]
# Create binary columns for G and C presence in these specific columns
for col in gc_cols:
    X[f'_{col}_is_gc'] = (X[col].isin(['G', 'C'])).astype(int)

# Sum them up to get a local GC count feature
X['local_gc_count'] = X[[f'_{col}_is_gc' for col in gc_cols]].sum(axis=1)

# Feature 4: Purine/Pyrimidine Balance at Key Positions
# Purines (A, G) vs Pyrimidines (C, T).
# At the donor site, position +2 is often T (Pyrimidine) or A (Purine).
# At the acceptor site, position -2 is often A (Purine).
# Let's create a feature indicating if the key position -2 (attribute_29) is a Purine.
# Why: 'A' at -2 is common in IE sites.
X['pos_minus2_is_purine'] = (X['attribute_29'].isin(['A', 'G'])).astype(int)

# Feature 5: Interaction between Upstream and Downstream Bases
# Often, complementary or specific paired bases across the junction matter.
# Example: If -1 is G, +1 is G (Donor). If -1 is G, -2 is A (Acceptor).
# Let's look at the difference in 'GC-ness' between upstream 3 bases and downstream 3 bases.
# Upstream: attribute_28, attribute_29, attribute_30
# Downstream: attribute_31, attribute_32, attribute_33

upstream_gc_cols = ['attribute_28', 'attribute_29', 'attribute_30']
downstream_gc_cols = ['attribute_31', 'attribute_32', 'attribute_33']

# Calculate GC count upstream
X['up_gc_count'] = 0
for col in upstream_gc_cols:
    X[f'_{col}_is_gc'] = (X[col].isin(['G', 'C'])).astype(int)
    X['up_gc_count'] += X[f'_{col}_is_gc']

# Calculate GC count downstream
X['down_gc_count'] = 0
for col in downstream_gc_cols:
    X[f'_{col}_is_gc'] = (X[col].isin(['G', 'C'])).astype(int)
    X['down_gc_count'] += X[f'_{col}_is_gc']

# Feature: GC Imbalance (Upstream - Downstream)
# Why: Splice sites often have specific GC biases in the immediate 5' and 3' flanks.
# Donor sites tend to be GC-rich in the 5' flank (intronic side? No, exonic side is 5').
# Actually, introns are often AT-rich, exons GC-rich. 
# For Donor (Exon-Intron): Exon (5') is GC rich, Intron (3') is AT rich. So Up (Exon) > Down (Intron) in GC?
# For Acceptor (Intron-Exon): Intron (5') is AT rich, Exon (3') is GC rich. So Up (Intron) < Down (Exon) in GC?
# This feature captures this directional bias.
X['gc_imbalance'] = X['up_gc_count'] - X['down_gc_count']

# Clean up temporary helper columns
temp_cols = [f'_{col}_is_gc' for col in gc_cols + upstream_gc_cols + downstream_gc_cols]
X.drop(columns=temp_cols, inplace=True)

# Update list of categorical columns to include the new derived features if they are treated as categorical?
# The derived features (donor_core_match, acceptor_core_match, local_gc_count, pos_minus2_is_purine, gc_imbalance) are now numeric (int/float).
# The original categorical_cols list only contains the original object columns.
# We need to split the preprocessor into numerical and categorical parts.

# Identify the new numerical derived features
derived_numeric_cols = [
    'donor_core_match', 
    'acceptor_core_match', 
    'local_gc_count', 
    'pos_minus2_is_purine', 
    'gc_imbalance'
]

# Ensure these are float for numerical processing
for col in derived_numeric_cols:
    X[col] = X[col].astype(float)

# Define the preprocessor with both numerical and categorical transformers
preprocessor = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', derived_numeric_cols),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), categorical_cols)
    ]
)
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling must be a STEP of the pipeline assigned to `model`, never a standalone
# fit_transform on X. Put the comment here and the step in ALGORITHM_SELECTION.
# No scaling is required for tree-based models.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.ensemble import RandomForestClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Construct the full pipeline: Preprocessor -> Classifier
# RandomForestClassifier is chosen for its ability to handle non-linear relationships and high-dimensional categorical data.
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
        class_weight='balanced'  # Handle class imbalance as per plan
    ))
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
import random
import numpy as np
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === IMPORTS_START ===
import pandas as pd
import numpy as np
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
# - Donor sites (c1) typically have 'GU' (or 'GT') at positions 3-4 (attributes 2-3 usually, or 3-4 depending on indexing).
# - Acceptor sites (c2) typically have 'AG' at positions 59-60 (attributes 58-59 usually).
# - Standard Splice Junction datasets (Genbank) have 60 nucleotides: 30 upstream, 30 downstream.
# - Positions -3 to -1 (upstream) and +1 to +3 (downstream) are critical.
# - In a 60-length sequence centered on the junction:
#   - If index 0 is -30, index 29 is -1, index 30 is +1, index 59 is +30.
#   - Donor (EI) consensus: ...AG|GTA... -> Pos -1 (A), 0 (G), +1 (G), +2 (T/A), +3 (A).
#     Wait, standard notation: Exon-Intron (Donor) has motif GT...AG at the junction.
#     The junction is between pos 30 and 31 in 0-indexed 60-mer? Or is it 1-indexed?
#     Usually, the 60-mer is centered. 
#     Let's assume standard alignment: 
#     attribute_1 ... attribute_30 (upstream), attribute_31 ... attribute_60 (downstream).
#     Donor (EI): The junction is at the end of the exon. Motif is GT. 
#     So attribute_30 should be 'T' (or 'U' in RNA, but DNA is 'T') and attribute_31 should be 'G'?
#     Actually, the consensus for Donor is 5'-...AG|GTA...-3'. The '|' is the junction.
#     So attribute_30 is 'G' and attribute_31 is 'G'? No, usually it's G-T at the exon end and G-A at the intron start.
#     Let's look at the specific columns provided:
#     attribute_30 is upstream, attribute_31 is downstream.
#     Common motif for Donor (EI): Exon ends with GT. Intron starts with AG.
#     So attribute_30 = 'T', attribute_31 = 'G' is a strong indicator for c1 (Donor).
#     Common motif for Acceptor (IE): Intron ends with AG. Exon starts with ...
#     So attribute_30 = 'G', attribute_31 = 'A' is a strong indicator for c2 (Acceptor).

# Feature 1: Donor Site Signature (c1)
# Why: The invariant 'GT' dinucleotide at the exon-intron boundary is the strongest signal for Donor sites.
# We check if attribute_30 is 'T' and attribute_31 is 'G'.
X['donor_gt_signal'] = ((X['attribute_30'] == 'T') & (X['attribute_31'] == 'G')).astype(int)

# Feature 2: Acceptor Site Signature (c2)
# Why: The invariant 'AG' dinucleotide at the intron-exon boundary is the strongest signal for Acceptor sites.
# We check if attribute_30 is 'G' and attribute_31 is 'A'.
X['acceptor_ag_signal'] = ((X['attribute_30'] == 'G') & (X['attribute_31'] == 'A')).astype(int)

# Feature 3: GC Content Difference (Upstream vs Downstream)
# Why: Exons are generally GC-rich, Introns are AT-rich. 
# For Donor (Exon-Intron), the upstream side (Exon) should have higher GC content than the downstream side (Intron).
# For Acceptor (Intron-Exon), the upstream side (Intron) should have lower GC content than the downstream side (Exon).
# We calculate a proxy for local GC bias by comparing the last few bases of the upstream region (attrs 28-30) 
# with the first few bases of the downstream region (attrs 31-33).
# This is a 'difference of two columns' logic applied to aggregated binary indicators.

# Helper: Create binary indicators for G/C in specific columns
# Upstream critical region: attribute_28, attribute_29, attribute_30
# Downstream critical region: attribute_31, attribute_32, attribute_33

# Calculate GC count in Upstream Critical Region (UCR)
# We sum the number of G or C bases in attributes 28, 29, 30.
# Since we cannot use .sum() on the whole dataframe for stats, we compute row-wise.
# X['attribute_28'].isin(['G', 'C']).astype(int) creates a 0/1 column.
# We add these row-wise.
X['ucr_gc_count'] = (
    X['attribute_28'].isin(['G', 'C']).astype(int) +
    X['attribute_29'].isin(['G', 'C']).astype(int) +
    X['attribute_30'].isin(['G', 'C']).astype(int)
)

# Calculate GC count in Downstream Critical Region (DCR)
# We sum the number of G or C bases in attributes 31, 32, 33.
X['dcr_gc_count'] = (
    X['attribute_31'].isin(['G', 'C']).astype(int) +
    X['attribute_32'].isin(['G', 'C']).astype(int) +
    X['attribute_33'].isin(['G', 'C']).astype(int)
)

# Feature: GC Bias (UCR - DCR)
# Why: Captures the directional GC preference. Positive values favor Exon-upstream (Donor), 
# negative values favor Intron-upstream (Acceptor). This helps distinguish c1 from c2 and both from c0.
X['gc_bias'] = X['ucr_gc_count'] - X['dcr_gc_count']

# Feature 4: Purine/Pyrimidine Balance at Junction
# Why: Specific bases at positions -1 (+1) and +1 (+1) are highly conserved.
# Donor: -1 is often A or G (Purine). 
# Acceptor: -1 is often G (Purine).
# Let's check if attribute_30 (pos -1) is a Purine (A or G).
# This is a binary feature indicating if the base immediately upstream of the junction is a Purine.
# Why: Helps separate splice sites (often Purine at -1) from non-splice sites which may have Pyrimidines.
X['pos_minus1_is_purine'] = X['attribute_30'].isin(['A', 'G']).astype(int)

# Feature 5: Interaction of Bases at +1 and +2
# Why: The second base of the intron (+2) is often T or A for Donors, and A for Acceptors.
# Let's create a feature that checks if attribute_31 (pos +1) is 'G' and attribute_32 (pos +2) is 'A' or 'T'.
# This captures the 'GA' or 'GT' motif at the start of the intron, common in both splice types but with different frequencies.
# Actually, a better interaction is the 'GT' vs 'AG' motif already captured.
# Let's try a ratio-like interaction: Is the downstream start (attr 31) 'G' AND upstream end (attr 30) 'T'? (Donor)
# We already have donor_gt_signal.
# Let's look at attribute_29 (pos -2) and attribute_30 (pos -1).
# Donor consensus: ...ATG|... or ...AGG|... 
# Let's check if attribute_29 is 'A' and attribute_30 is 'T' (Part of ATGT donor motif).
X['donor_at_signal'] = ((X['attribute_29'] == 'A') & (X['attribute_30'] == 'T')).astype(int)

# Ensure derived features are numeric
derived_numeric_cols = [
    'donor_gt_signal', 
    'acceptor_ag_signal', 
    'ucr_gc_count', 
    'dcr_gc_count', 
    'gc_bias', 
    'pos_minus1_is_purine', 
    'donor_at_signal'
]

for col in derived_numeric_cols:
    X[col] = X[col].astype(float)

# Define the preprocessor with both numerical and categorical transformers
# The derived features are numeric, so they pass through as is.
# The original categorical columns are encoded.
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
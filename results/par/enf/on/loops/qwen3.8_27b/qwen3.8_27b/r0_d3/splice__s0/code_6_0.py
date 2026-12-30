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
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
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
# === FEATURE ENGINEERING: DOMAIN-DERIVED FEATURES ===
# Context: Splice-junction gene sequences.
# attribute_1 to attribute_6: 5' exon (upstream of donor site)
# attribute_7 to attribute_26: Donor site (Intron/Exon boundary, EI/Donor)
# attribute_27 to attribute_46: Intron (inside intron)
# attribute_47 to attribute_58: Acceptor site (Exon/Intron boundary, IE/Acceptor)
# attribute_59 to attribute_60: 3' exon (downstream of acceptor site)

# Standard Splice Site Consensus:
# Donor (5' splice site): AG|GTAAGT (positions 7,8 are usually G,A; 9-14 vary but G at 7 is critical)
# Acceptor (3' splice site): CTGTAAGT (positions 47-58, usually AG|G at 57,58)

# 1. Donor Site Conservation: Check if the consensus 'AG' is present at the invariant donor positions (7,8).
#    High conservation here is a strong positive signal for a true splice site.
X['donor_AG_consensus'] = (X['attribute_7'] == 'A') & (X['attribute_8'] == 'G')

# 2. Acceptor Site Conservation: Check if the consensus 'AG' is present at the invariant acceptor positions (57,58).
#    Similar to donor, this is a critical regulatory motif.
X['acceptor_AG_consensus'] = (X['attribute_57'] == 'A') & (X['attribute_58'] == 'G')

# 3. GC Content in Donor Region: GC-rich regions near splice sites influence binding affinity.
#    We calculate a binary indicator if the local GC content in the immediate donor vicinity (pos 6-10) is high.
#    This acts as a threshold feature based on domain knowledge of GC bias in splice sites.
gc_donor_cols = ['attribute_6', 'attribute_7', 'attribute_8', 'attribute_9', 'attribute_10']
X['donor_gc_content'] = (X[gc_donor_cols].apply(lambda row: (row == 'G').sum() + (row == 'C').sum(), axis=1) >= 2)

# 4. GC Content in Acceptor Region: Similarly, GC content around the acceptor site is predictive.
#    Positions 55-60 are the immediate vicinity.
gc_acceptor_cols = ['attribute_55', 'attribute_56', 'attribute_57', 'attribute_58', 'attribute_59', 'attribute_60']
X['acceptor_gc_content'] = (X[gc_acceptor_cols].apply(lambda row: (row == 'G').sum() + (row == 'C').sum(), axis=1) >= 3)

# 5. Exon-Intron Boundary Strength: Interaction between the last exon base (pos 6) and first intron base (pos 7).
#    Certain dinucleotide junctions are more common than others.
X['donor_junction_AG'] = (X['attribute_6'] == 'A') | (X['attribute_6'] == 'G') # Exon ending in A/G is common

# 6. Intron Length Proxy / Structural Feature:
#    While we don't have length, we can look at the 'signature' of the intron.
#    Introns often start with GT and end with AG. We already captured the AG end.
#    Let's check the start of the intron (pos 7) is G, which is part of the GT dinucleotide.
X['intron_start_G'] = (X['attribute_7'] == 'G')

# 7. Exon Signature: The base immediately preceding the donor site (pos 6) often has a preference.
#    Pos 6 is often G or A.
X['exon5_end_GC'] = (X['attribute_6'] == 'G') | (X['attribute_6'] == 'C')

# 8. 3' Exon Signature: The base immediately following the acceptor site (pos 59) often has a preference.
#    Pos 59 is often G or A.
X['exon3_start_GC'] = (X['attribute_59'] == 'G') | (X['attribute_59'] == 'C')

# --- PREPROCESSING PIPELINE PREPARATION ---
# Identify categorical columns (all original attributes + new boolean derived features)
# Note: The new features are boolean (True/False). We will treat them as categorical 
# for OneHotEncoding to maintain consistency, or convert to int. 
# Given the instruction to use OneHotEncoder, we will cast them to strings or keep as bool and let OHE handle it.
# However, standard practice with pandas and OHE is to ensure they are treated as categories.

# Drop original categorical columns from X only if we were doing manual encoding, but here we use ColumnTransformer.
# We need to list ALL columns that will go into the 'cat' transformer.
# This includes the original 60 attributes AND the newly derived binary/boolean features.

derived_features = [
    'donor_AG_consensus', 
    'acceptor_AG_consensus', 
    'donor_gc_content', 
    'acceptor_gc_content', 
    'donor_junction_AG', 
    'intron_start_G', 
    'exon5_end_GC', 
    'exon3_start_GC'
]

# All categorical columns: original 60 + derived 8
categorical_cols = X.columns.tolist()

# Preprocessing Steps:
# 1. Impute missing values (though data says missing 0, safety first) with 'Missing'
# 2. One-Hot Encode all categorical features (original + derived)

preprocessor = ColumnTransformer(
    transformers=[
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
# Construct the full pipeline: Preprocessor -> SMOTE -> Classifier
# Using Imblearn Pipeline to allow resampling (SMOTE) between preprocessing and classification.
# SMOTE is applied inside the fold to prevent data leakage.
# RandomUnderSampler is also available but SMOTE is selected per requirements to boost minority classes.
# We keep class_weight='balanced' as a secondary measure, though SMOTE is the primary balancing mechanism.

# Note: SMOTE requires numerical input. The preprocessor (ColumnTransformer) outputs a numerical matrix.
# Therefore, the order is: Preprocessor -> SMOTE -> Classifier.

# We need to ensure the preprocessor step produces a numpy array or DataFrame that SMOTE can handle.
# The existing preprocessor in FEATURE_ENGINEERING uses ColumnTransformer which outputs a numpy array by default (sparse_output=False).

model = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('sampler', SMOTE(random_state=42, k_neighbors=5)),
    ('classifier', RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
        class_weight='balanced'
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
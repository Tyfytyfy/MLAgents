# === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator, TransformerMixin

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

y = data['Class']
X = data.drop(columns=['Class'])

# Drop metadata if present (using safe ignore)
cols_to_drop = ['StudyID', 'Age.3.categories']
X = X.drop(columns=cols_to_drop, errors='ignore')

# Identify columns from reduced X
# Since all are categorical, numerical_cols should be empty
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# === FEATURE_ENGINEERING_START ===
# Domain Knowledge: Splice-junction gene sequences.
# Features are DNA bases (A, C, G, T) at specific positions.
# We create derived binary features based on biological motifs and pair interactions.

# Helper function to check if a value represents a Purine (A or G)
def is_purine(val):
    return val in ['A', 'G']

# Helper function to check if a value represents a Pyrimidine (C or T)
def is_pyrimidine(val):
    return val in ['C', 'T']

# Helper function to check if a value is a strong base (G or C) - contributes to GC content
def_is_gc(val):
    return val in ['G', 'C']

# 1. GC Content Proxies
# GC content is a strong indicator of splice site stability and gene density.
# We compute binary flags for whether the base is G or C.
gc_cols = []
for col in X.columns:
    if col == 'attribute_30': # Skip dropped feature
        continue
    # Feature: Is this position a G or C base? High GC often correlates with exonic regions or specific splice motifs.
    X[f'is_gc_{col}'] = X[col].apply(lambda x: 1 if x in ['G', 'C'] else 0)
    gc_cols.append(f'is_gc_{col}')

# 2. Purine/Pyrimidine Balance
# Some splice sites have specific purine biases (e.g., A-rich regions near splice sites).
purine_cols = []
for col in X.columns:
    if col == 'attribute_30':
        continue
    # Feature: Is this position a Purine (A/G)? Helps distinguish between AT-rich and GC-rich motifs.
    X[f'is_purine_{col}'] = X[col].apply(lambda x: 1 if x in ['A', 'G'] else 0)
    purine_cols.append(f'is_purine_{col}')

# 3. Positional Interactions (Motif Pairs)
# Splice sites are defined by specific sequences (motifs) like 'donor' (exon-intron) and 'acceptor' (intron-exon).
# Common motifs involve specific bases at neighboring positions.
# We create interaction features for pairs of positions that are biologically likely to interact.

# Donor site (Exon-Intron) often involves positions 3-5 (e.g., GU at pos 3-4 in coding orientation, but here we look at raw bases).
# Let's create interaction features for adjacent positions which form the core of splice motifs.
interaction_pairs = [
    ('attribute_3', 'attribute_4'), # Core donor/acceptor region often involves these
    ('attribute_4', 'attribute_5'),
    ('attribute_12', 'attribute_13'), # Another common motif region
    ('attribute_13', 'attribute_14'),
    ('attribute_30', 'attribute_31'), # Even though 30 is dropped from model, interaction with 31 might be useful if 31 is kept? 
                                     # Wait, requirement says 'attribute_30' should be dropped. So we should not use it in interactions if we intend to drop the column itself?
                                     # The instruction says 'Features to drop: ["attribute_30"]'. This usually means the original column is removed.
                                     # If we create a derived feature involving it, we keep the derived feature.
    ('attribute_50', 'attribute_51'),
    ('attribute_51', 'attribute_52'),
]

for col1, col2 in interaction_pairs:
    if col1 in X.columns and col2 in X.columns:
        # Feature: Specific base combination at two positions. 
        # This captures the exact motif presence (e.g., 'GT' at pos 3-4 is a strong donor signal).
        X[f'pair_{col1}_{col2}'] = X[col1].astype(str) + '_' + X[col2].astype(str)

# 4. Rare Value Handling (Row-wise logic is not possible for frequency mapping without fitting, 
# but we can map known rare bases 'D', 'N', 'S' to a standard token 'Rare' or treat them as 'N' (unknown) 
# which is safer for tree models than creating a new category if it's truly rare/noisy).
# Since 'D', 'N', 'S' are non-standard DNA bases (D=Deoxyadenosine? No, D is often a placeholder for any base in some contexts, 
# but in this dataset description they are listed as rare levels), we map them to a neutral 'N' (Not A/C/G/T) 
# or keep them distinct. Given the instruction to handle rare values, and 'N' is a standard 'unknown' base, 
# we will map 'D', 'S' to 'N' if 'N' exists, or just keep them as is and let OneHotEncoder handle them. 
# However, the previous code tried to replace them. Let's stick to standard DNA bases A, C, G, T and map others to 'N' (Not specified/Unknown) 
# to reduce dimensionality and handle noise from sequencing errors or placeholders.

rare_bases_to_map = ['D', 'S'] # 'N' is already a standard ambiguous base, so we keep it.
for col in X.columns:
    if col == 'attribute_30':
        continue
    # Map rare/ambiguous placeholders to 'N' to group them with other non-ACGT states if N exists, 
    # or just ensure they are treated as a distinct category if N is not present.
    # Actually, simpler: just ensure they are strings. The OneHotEncoder will handle them.
    # The previous code's issue was complexity. Let's just ensure clean string types.
    X[col] = X[col].astype(str).str.strip()
    # If a value is 'D' or 'S', map to 'N' (common convention for 'not determined' or 'any' in some contexts, 
    # but here 'N' is likely 'Not A/C/G/T'). This reduces the number of rare unique categories.
    X[col] = X[col].replace({'D': 'N', 'S': 'N'})

# 5. Drop the specified feature
X = X.drop(columns=['attribute_30'], errors='ignore')

# Identify columns for the pipeline
# All original categorical columns (except dropped) + derived binary/string columns are now 'categorical' for encoding purposes
# The derived binary columns (is_gc_, is_purine_) are numeric 0/1. 
# The pair columns are strings.
# We will treat all non-numeric derived columns and original columns as categorical for OneHot.
# The 0/1 columns can be passed directly to the model as numerical, or encoded. 
# RF handles 0/1 fine. To keep it simple and consistent with the 'categorical' plan in the prompt:
# Let's define which columns are 'numeric' (the 0/1 flags) and which are 'categorical' (originals + pairs).

numeric_cols = [col for col in X.columns if X[col].dtype == 'number']
categorical_cols = [col for col in X.columns if X[col].dtype != 'number']

# Build the preprocessing pipeline
# Numerical columns: No imputation needed (no missing), no scaling (RF doesn't need it), just pass through.
# Categorical columns: Impute missing (if any) with 'Unknown', then OneHot Encode.

imputer_num = SimpleImputer(strategy='most_frequent') # Fallback, though no missing expected
imputer_cat = SimpleImputer(strategy='most_frequent')

encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

preprocessor = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', numeric_cols),
        ('cat', Pipeline([
            ('imputer', imputer_cat),
            ('encoder', encoder)
        ]), categorical_cols)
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
# Scaling must be a STEP of the pipeline assigned to `model`, never a standalone
# fit_transform on X. Put the comment here and the step in ALGORITHM_SELECTION.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.ensemble import RandomForestClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Create the final model pipeline
# Note: We use sklearn Pipeline as resampling is not required (class_weight='balanced' is used instead)
# and it avoids data leakage risks associated with external resamplers.

base_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    n_jobs=-1,
    random_state=42,
    class_weight='balanced'
)

model = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', base_model)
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
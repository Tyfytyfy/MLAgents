# === IMPORTS_START ===
# === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import SelectFromModel

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

y = data['Class']
X = data.drop(columns=['Class'])

# Drop metadata if present (using safe ignore)
cols_to_drop = ['StudyID', 'Age.3.categories']
X = X.drop(columns=cols_to_drop, errors='ignore')

# Identify columns from reduced X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Encode target variable to integers if it's categorical
if y.dtype == 'object' or y.dtype.name == 'category':
    le = LabelEncoder()
    y = le.fit_transform(y)
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# The root cause of the previous error was that SimpleImputer, when used in a pipeline,
# may convert the input to a numpy array before the next step receives it.
# The RareValueReplacer transformer expects a DataFrame to access columns and dtypes.
# To fix this, we apply the rare value replacement directly to the DataFrame in the data loading
# or feature engineering phase, BEFORE it enters the sklearn pipeline.

# Apply rare value replacement directly to DataFrame
rare_values = ['D', 'N', 'S']
for col in X.columns:
    if X[col].dtype == 'object' or X[col].dtype.name == 'category':
        for rare_val in rare_values:
            X[col] = X[col].replace(rare_val, 'Rare')

# --- DERIVED FEATURES (Domain Knowledge: Splice Junctions) ---
# Domain Context:
# - Classes: c0 (non-splice), c1 (EI site/donor), c2 (IE site/acceptor)
# - Donor site (c1) motif typically starts with GT (positions 1-2).
# - Acceptor site (c2) motif typically ends with AG (positions 59-60).
# - Non-splice (c0) often lacks these specific conserved patterns.

# 1. Donor Site Indicator (GT at start)
# Explanation: Splice donor sites (exon-to-intron) are highly conserved and almost always start with 'G' followed by 'T'.
# This binary feature helps distinguish class c1 (donors) from others.
X['is_donor_start_GT'] = ((X['attribute_1'] == 'G') & (X['attribute_2'] == 'T')).astype(int)

# 2. Acceptor Site Indicator (AG at end)
# Explanation: Splice acceptor sites (intron-to-exon) are highly conserved and almost always end with 'A' followed by 'G'.
# This binary feature helps distinguish class c2 (acceptors) from others.
X['is_acceptor_end_AG'] = ((X['attribute_59'] == 'A') & (X['attribute_60'] == 'G')).astype(int)

# 3. Purine Content at Key Positions
# Explanation: Purines (A, G) are often overrepresented in splice sites compared to pyrimidines.
# Counting purines in the first 3 positions (donor region) adds signal for class identification.
purines = ['A', 'G']
X['purines_first3'] = X[['attribute_1', 'attribute_2', 'attribute_3']].apply(lambda row: sum(1 for val in row if val in purines), axis=1)

# 4. Pyrimidine Content at Key Positions
# Explanation: Pyrimidines (C, T) balance the sequence. High pyrimidine content in the last 3 positions (acceptor region)
# might indicate non-splice or specific acceptor variants.
pyrimidines = ['C', 'T']
X['pyrimidines_last3'] = X[['attribute_58', 'attribute_59', 'attribute_60']].apply(lambda row: sum(1 for val in row if val in pyrimidines), axis=1)

# 5. Conserved 'G' at Position 1
# Explanation: The 'G' at the first position of the exon (donor) is one of the most strictly conserved nucleotides in eukaryotic splicing.
X['pos1_is_G'] = (X['attribute_1'] == 'G').astype(int)

# 6. Conserved 'A' at Position 59
# Explanation: The 'A' at the penultimate position of the intron (acceptor) is strictly conserved.
X['pos59_is_A'] = (X['attribute_59'] == 'A').astype(int)

# 7. Mismatch in Donor Motif
# Explanation: If it's not GT at the start, it's likely not a standard donor. This interacts with class c1.
# We create a binary flag for 'Non-Standard Donor Start' to help the tree split on non-c1 cases.
X['non_std_donor_start'] = ((X['attribute_1'] != 'G') | (X['attribute_2'] != 'T')).astype(int)

# 8. Mismatch in Acceptor Motif
# Explanation: If it's not AG at the end, it's likely not a standard acceptor. Helps split on non-c2 cases.
X['non_std_acceptor_end'] = ((X['attribute_59'] != 'A') | (X['attribute_60'] != 'G')).astype(int)

# 9. GC Content in Donor Region (Positions 1-3)
# Explanation: GC content affects DNA stability and protein binding. High GC in the 5' splice site is common.
# We map bases to GC score (0 or 1) and sum them.
gc_map = {'G': 1, 'C': 1, 'A': 0, 'T': 0}
X['gc_score_donor'] = X[['attribute_1', 'attribute_2', 'attribute_3']].apply(lambda row: sum(gc_map.get(val, 0) for val in row), axis=1)

# 10. GC Content in Acceptor Region (Positions 58-60)
# Explanation: Similar to donor, GC content in the 3' splice site region is informative for acceptor recognition.
X['gc_score_acceptor'] = X[['attribute_58', 'attribute_59', 'attribute_60']].apply(lambda row: sum(gc_map.get(val, 0) for val in row), axis=1)

# --- PREPROCESSING PIPELINE ---
# Now build the preprocessing pipeline with only imputation and encoding
imputer = SimpleImputer(strategy='most_frequent')
encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

preprocessor = Pipeline([
    ('imputer', imputer),
    ('encoder', encoder)
])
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
# === ALGORITHM_SELECTION_START ===

# === HYPERPARAMETERS_START ===
# === HYPERPARAMETERS_START ===
from sklearn.ensemble import RandomForestClassifier

base_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    n_jobs=-1,
    random_state=42,
    class_weight='balanced'
)

feature_selector = SelectFromModel(
    ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    threshold='mean'
)

model = Pipeline([
    ('preprocessor', preprocessor),
    ('feature_selection', feature_selector),
    ('classifier', base_model)
])
# === HYPERPARAMETERS_END ===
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
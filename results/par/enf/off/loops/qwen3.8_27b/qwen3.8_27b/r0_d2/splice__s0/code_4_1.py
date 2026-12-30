# === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, mutual_info_classif, SelectFromModel
from sklearn.base import clone

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')
y = data['Class']
X = data.drop(columns=['Class'])

# Encode target to integers if it's categorical strings
if y.dtype == 'object':
    classes = sorted(y.unique())
    class_to_int = {c: i for i, c in enumerate(classes)}
    y = y.map(class_to_int).astype(int)
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Identify column types
# Check if the data contains string/object columns (typical for DNA sequences)
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()

# If the data is already numeric (e.g., one-hot encoded or 0-3 mapping), treat all as numerical
if not categorical_cols:
    # Assume all columns are numerical features
    all_features = X.columns.tolist()
    preprocessor = None # No preprocessing needed if already numeric, but we need a passthrough or just use the columns directly
    # However, to keep the pipeline structure consistent, we can use a simple passthrough or just pass X directly.
    # But the prompt implies a pipeline. Let's use a ColumnTransformer with passthrough for all columns.
    # Actually, if X is numeric, we can just skip OHE.
    # Let's create a preprocessor that does nothing (passthrough) or just use the columns in the pipeline directly.
    # For simplicity and robustness, if no categorical cols, we treat all as numerical and skip OHE.
    # We will define the pipeline to handle this case.
    
    # If X is all numeric, we don't need OHE.
    # We'll set a flag to indicate no OHE is needed.
    use_ohe = False
    
    # We need to ensure the pipeline works. If no OHE, we just pass the data.
    # A ColumnTransformer with 'passthrough' for all columns is the way.
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', 'passthrough', all_features)
        ]
    )
else:
    # Standard case: Categorical DNA sequences
    use_ohe = True
    
    # Domain Knowledge: Splice-junction gene sequences (DNA).
    # Map rare bases to 'Rare' to handle them consistently.
    rare_values = ['D', 'N', 'S']
    for col in categorical_cols:
        X[col] = X[col].replace(rare_values, 'Rare')

    # --- DERIVED FEATURES (Row-wise, Domain-Driven) ---
    
    # 1. Consistency/Repetition Features
    X['feat_attr1_eq_attr2'] = (X['attribute_1'] == X['attribute_2']).astype(int)
    X['feat_gt_motif_1_2'] = ((X['attribute_1'] == 'G') & (X['attribute_2'] == 'T')).astype(int)
    X['feat_ag_motif_59_60'] = ((X['attribute_59'] == 'A') & (X['attribute_60'] == 'G')).astype(int)

    # 2. Base Composition Ratios (Proxies for GC Content)
    X['feat_attr1_is_gc'] = X['attribute_1'].isin(['G', 'C']).astype(int)
    X['feat_attr60_is_gc'] = X['attribute_60'].isin(['G', 'C']).astype(int)

    # 3. Interaction Features (Co-occurrence)
    X['feat_attr1_eq_attr10'] = (X['attribute_1'] == X['attribute_10']).astype(int)
    X['feat_attr15_eq_attr25'] = (X['attribute_15'] == X['attribute_25']).astype(int)

    # 4. Rare Base Presence Flags
    X['feat_attr1_is_rare'] = (X['attribute_1'] == 'Rare').astype(int)
    X['feat_attr60_is_rare'] = (X['attribute_60'] == 'Rare').astype(int)

    # Add derived features to the list of columns to be processed
    # Since they are binary (0/1), they can be treated as numerical or categorical.
    # Treating them as numerical is more efficient for tree-based models.
    # However, to keep the pipeline simple with a single OHE step as in the previous attempt,
    # we can either:
    # 1. Add them to categorical_cols and let OHE encode them (redundant but safe).
    # 2. Create a separate numerical transformer for them.
    
    # Better approach: Separate numerical and categorical columns and use a proper ColumnTransformer.
    
    derived_num_cols = [
        'feat_attr1_eq_attr2',
        'feat_gt_motif_1_2',
        'feat_ag_motif_59_60',
        'feat_attr1_is_gc',
        'feat_attr60_is_gc',
        'feat_attr1_eq_attr10',
        'feat_attr15_eq_attr25',
        'feat_attr1_is_rare',
        'feat_attr60_is_rare'
    ]
    
    # The original categorical columns remain categorical
    # The derived columns are numerical
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols),
            ('num', 'passthrough', derived_num_cols)
        ]
    )
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# No scaling is applied as per requirements for categorical/tree-based data.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
# We will use a standard Pipeline.
# The previous Wrapper class was removed to simplify the flow and ensure compatibility with feature importance extraction.
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Define the classifier
clf = RandomForestClassifier(
    n_estimators=200, 
    max_depth=None, 
    min_samples_split=5, 
    min_samples_leaf=2, 
    n_jobs=-1, 
    random_state=42,
    class_weight='balanced'
)

# Feature Selection Strategy:
# Use SelectFromModel with ExtraTreesClassifier for feature importance based selection.
# This step learns from data, so it must be part of the pipeline.
selector = SelectFromModel(
    ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1), 
    threshold=0.01 # Lower threshold to keep more features, avoiding the 0-feature issue
)

model = Pipeline([
    ('preprocessor', preprocessor),
    ('selector', selector),
    ('classifier', clf)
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
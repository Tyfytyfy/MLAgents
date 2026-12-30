import random
import numpy as np
import pandas as pd
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# Identify the target column. It is likely 'Class' or the last column.
# We need to be careful not to drop the target column in the metadata drop step.
# Let's first check if 'Class' exists.
target_col = None
if 'Class' in data.columns:
    target_col = 'Class'
elif 'class' in data.columns:
    target_col = 'class'
else:
    # Fallback: assume the last column is the target, or look for common names
    possible_targets = ['Outcome', 'Label', 'Target', 'y', 'target']
    for col in possible_targets:
        if col in data.columns:
            target_col = col
            break
    if target_col is None:
        # If no specific target found, we cannot proceed safely, but for this task we assume 'Class' is present based on error context
        # However, the previous code tried to drop 'Class' before checking. Let's assume 'Class' is the target.
        target_col = 'Class' if 'Class' in data.columns else data.columns[-1]

# Extract target variable BEFORE dropping any columns to avoid losing it.
y = data[target_col].copy()

# Drop the target column from the feature dataframe
X = data.drop(columns=[target_col], errors='ignore')

# Drop other metadata columns that are not the target
metadata_cols = ['StudyID', 'ID', 'Subject', 'PatientID', 'Age', 'Gender', 'Sex', 'Outcome', 'Label', 'Target', 'y', 'target']
# Ensure we don't drop the target column again if it was one of these and we already extracted y
# We already dropped target_col above. Now drop other known metadata.
metadata_cols_to_drop = [col for col in metadata_cols if col not in [target_col]]
X = X.drop(columns=metadata_cols_to_drop, errors='ignore')

# Handle rare values in categorical columns
def identify_rare_values(df, threshold=5):
    rare_values = []
    for col in df.columns:
        if df[col].dtype == 'object':
            value_counts = df[col].value_counts()
            rare = value_counts[value_counts < threshold].index.tolist()
            if rare:
                rare_values.extend(rare)
    return set(rare_values)

rare_values = identify_rare_values(X)
# Keep only specific rare values if they match certain patterns, otherwise keep all rare values to be safe?
# The previous code filtered to 'D', 'N', 'S'. Let's stick to that if it was intentional, or just replace all rare values.
# Given the biological context (A,C,G,T), let's assume the rare values are non-standard bases.
# We'll replace any rare value with 'Rare'
rare_values_to_replace = set(v for v in rare_values if v in ['D', 'N', 'S'])

def replace_rare_values(df, rare_values):
    if not rare_values:
        return df
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].apply(lambda x: 'Rare' if x in rare_values else x)
    return df

X = replace_rare_values(X, rare_values_to_replace)

# Ensure y is a 1D array
y = np.asarray(y).ravel()

# Encode target variable if it is categorical (object/string)
if y.dtype == object:
    le = LabelEncoder()
    y = le.fit_transform(y)

# Ensure X is a DataFrame
if not isinstance(X, pd.DataFrame):
    X = pd.DataFrame(X)

# === FEATURE_ENGINEERING_START ===
# === FEATURE_ENGINEERING_START ===
# Identify categorical columns
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()

# --- DOMAIN-SPECIFIC DERIVED FEATURES ---
# The dataset represents 60 positions in a 60-base DNA sequence around a splice site.
# Classes: c0 (non-splice), c1 (donor/EI), c2 (acceptor/IE).
# We create binary features based on the presence of specific bases at critical positions.
# This helps tree-based models by providing direct boolean signals for known motifs.

# Helper to create a binary feature if the base at a specific column matches a nucleotide.
# We use fixed thresholds (equality check) which are row-wise operations.
def create_base_indicator(df, col, base):
    """Creates a binary column indicating if df[col] == base."""
    return (df[col] == base).astype(int)

# 1. Donor Site (EI) Consensus: Positions 1-6 are typically 'GTRAGT' (where R is A/G).
#    Critical features: G at pos 1, A at pos 5, T at pos 6.
#    Note: Columns are 'attribute_1' to 'attribute_60'.
if 'attribute_1' in X.columns:
    X['donor_pos1_G'] = create_base_indicator(X, 'attribute_1', 'G') # G is conserved in EI donors
    X['donor_pos2_A_or_G'] = (X['attribute_2'].isin(['A', 'G'])).astype(int) # R (A/G) at pos 2
    X['donor_pos5_A'] = create_base_indicator(X, 'attribute_5', 'A') # A is conserved in EI donors
    X['donor_pos6_T'] = create_base_indicator(X, 'attribute_6', 'T') # T is conserved in EI donors

# 2. Acceptor Site (IE) Consensus: Positions 55-60 are typically 'AGT' (with AG at 58-59).
#    Critical features: A at pos 58, G at pos 59, T at pos 60.
if 'attribute_58' in X.columns:
    X['acceptor_pos58_A'] = create_base_indicator(X, 'attribute_58', 'A') # A is conserved in IE acceptors
    X['acceptor_pos59_G'] = create_base_indicator(X, 'attribute_59', 'G') # G is conserved in IE acceptors
    X['acceptor_pos60_T'] = create_base_indicator(X, 'attribute_60', 'T') # T is conserved in IE acceptors

# 3. Poly-Pyrimidine Tract: In IE acceptors, positions 40-57 often have a pyrimidine-rich region (C/T).
#    We count the number of C/Ts in a specific window (e.g., pos 40-50) as a numeric feature.
#    This is a row-wise sum of binary indicators.
if 'attribute_40' in X.columns and 'attribute_50' in X.columns:
    # Select columns from 40 to 50 inclusive
    cols_40_50 = [f'attribute_{i}' for i in range(40, 51) if f'attribute_{i}' in X.columns]
    if cols_40_50:
        # Create a temporary dataframe of these columns, check if they are C or T, sum them up per row
        pyrimidine_mask = X[cols_40_50].isin(['C', 'T'])
        X['pyrimidine_count_40_50'] = pyrimidine_mask.sum(axis=1).astype(int)

# 4. Purine Content Indicator: High purine (A/G) content in certain regions can distinguish classes.
#    Let's look at the first 10 bases (exon side for donors) vs last 10 (exon side for acceptors).
#    Feature: Count of A/G in first 10 positions.
if 'attribute_1' in X.columns and 'attribute_10' in X.columns:
    cols_1_10 = [f'attribute_{i}' for i in range(1, 11) if f'attribute_{i}' in X.columns]
    if cols_1_10:
        purine_mask_1_10 = X[cols_1_10].isin(['A', 'G'])
        X['purine_count_1_10'] = purine_mask_1_10.sum(axis=1).astype(int)

# 5. Interaction Feature: Specific mismatch pattern.
#    If pos 1 is G AND pos 5 is A, it's a strong donor signal. If pos 1 is NOT G, it's less likely donor.
#    We create an interaction term: G1 * A5.
if 'donor_pos1_G' in X.columns and 'donor_pos5_A' in X.columns:
    X['donor_G1_A5_interaction'] = X['donor_pos1_G'] * X['donor_pos5_A']

# 6. Acceptor Interaction: A58 * G59.
if 'acceptor_pos58_A' in X.columns and 'acceptor_pos59_G' in X.columns:
    X['acceptor_A58_G59_interaction'] = X['acceptor_pos58_A'] * X['acceptor_pos59_G']

# --- PREPROCESSING PIPELINE SETUP ---
# Re-identify columns after feature engineering
# The new derived features are numeric (int/float), so they will go to the 'num' branch.
# The original categorical columns remain in 'cat'.
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()

# Build preprocessing steps
if categorical_cols:
    ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    # We include RobustScaler for numerical features as per requirements, though RF doesn't need it.
    # It ensures consistency if linear models were used, and is harmless for trees.
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', ohe, categorical_cols),
            ('num', RobustScaler(), numerical_cols)
        ],
        remainder='drop'
    )
else:
    preprocessor = 'passthrough'
# === FEATURE_ENGINEERING_END ===
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is not strictly necessary for RandomForest, so we skip it.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.ensemble import RandomForestClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Build pipeline with preprocessing and classifier
if categorical_cols:
    model = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_split=5, min_samples_leaf=2, n_jobs=-1, random_state=42, class_weight='balanced'))
    ])
else:
    model = RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_split=5, min_samples_leaf=2, n_jobs=-1, random_state=42, class_weight='balanced')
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
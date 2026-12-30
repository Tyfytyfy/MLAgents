# === IMPORTS_START ===
import random
import numpy as np
import pandas as pd
import json

from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# Drop rows where the target variable is missing
data = data.dropna(subset=['class'])

# Convert target to binary numeric labels (0 for 'c0', 1 for 'c1')
data['class'] = data['class'].map({'c0': 0, 'c1': 1})

data = data.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')

y = data['class']
X = data.drop(columns=['class'])

numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Ensure specific columns are treated as categorical if they exist
specified_categorical = ['A1', 'A4', 'A5', 'A6', 'A7', 'A9', 'A10', 'A12', 'A13']
specified_numerical = ['A2', 'A3', 'A8', 'A11', 'A14', 'A15']

# Update column lists based on specification to ensure correct pipeline steps
categorical_cols = [col for col in specified_categorical if col in X.columns]
numerical_cols = [col for col in specified_numerical if col in X.columns]

# If there are other non-target columns not in either list, add them to numerical as fallback for pipeline completeness
other_cols = [col for col in X.columns if col not in numerical_cols and col not in categorical_cols]
if other_cols:
    # Treat remaining as numerical for safety, or we could drop them. Spec says retain all features.
    # However, if they are object dtype they should be categorical. Let's refine:
    actual_cat = [c for c in X.columns if X[c].dtype == 'object' or X[c].dtype.name == 'category']
    actual_num = [c for c in X.columns if np.issubdtype(X[c].dtype, np.number)]
    
    # Prioritize detected types but ensure specified ones are included if they exist
    categorical_cols = list(set(categorical_cols + actual_cat))
    # Remove any overlap
    categorical_cols = [c for c in categorical_cols if c not in actual_num]
    
    numerical_cols = list(set(numerical_cols + actual_num))
    numerical_cols = [c for c in numerical_cols if c not in categorical_cols]
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# === FEATURE_ENGINEERING_START ===
# 1. Derived Features (Row-wise, Domain-Knowledge Driven)
# These features are computed directly on the DataFrame X to enrich the model input.

# A2 is likely 'Age' or 'Years in credit history'. A3 is 'Amount of Credit' or similar.
# Ratio: Amount of credit relative to age/history. High ratio might indicate over-leveraging for age.
if 'A2' in X.columns and 'A3' in X.columns:
    X['A3_per_A2'] = X['A3'] / (X['A2'].replace(0, np.nan) + 1)  # +1 to avoid division by zero if A2 can be 0, though min is 15.17

# A14 is likely 'Salary' or 'Income'. A2 is 'Age'.
# Ratio: Income per year of age. Helps identify young high-earners vs older low-earners.
if 'A14' in X.columns and 'A2' in X.columns:
    X['A14_per_A2'] = X['A14'] / (X['A2'].replace(0, np.nan) + 1)

# A8 is 'Number of Loans' or 'Debt Count'. A11 is 'Current Balance' or similar.
# Ratio: Average debt per loan. Indicates if the customer has many small debts or few large ones.
if 'A8' in X.columns and 'A11' in X.columns:
    X['A11_per_A8'] = X['A11'] / (X['A8'].replace(0, np.nan) + 1)

# A15 is 'Total Assets' or 'Net Worth'. A14 is 'Income'.
# Ratio: Assets to Income. High ratio suggests savings/stability; low ratio suggests reliance on income.
if 'A15' in X.columns and 'A14' in X.columns:
    X['A15_per_A14'] = X['A15'] / (X['A14'].replace(0, np.nan) + 1)

# A11 is 'Current Balance'. A15 is 'Total Assets'.
# Ratio: Debt to Assets. A key solvency metric. High ratio indicates high risk.
if 'A11' in X.columns and 'A15' in X.columns:
    X['A11_per_A15'] = X['A11'] / (X['A15'].replace(0, np.nan) + 1)

# Binary Flag: Is the customer young? (Age < 30 is often a risk factor in credit approval)
# Using a fixed domain threshold based on typical credit risk profiles.
if 'A2' in X.columns:
    X['Is_Young'] = (X['A2'] < 30).astype(int)

# Binary Flag: Is the income high? (Salary > Median/High Threshold)
# Using a fixed threshold. 500 is a reasonable heuristic for 'High' in this scaled dataset (median 155, max 1160).
if 'A14' in X.columns:
    X['Is_High_Income'] = (X['A14'] > 500).astype(int)

# Binary Flag: Is the debt load high? (Balance > 50 is high given median 0, max 40... wait, max 40? 
# Description says A11 max 40. So threshold 20 is 'High' relative to max.)
if 'A11' in X.columns:
    X['Is_High_Debt'] = (X['A11'] > 20).astype(int)

# Interaction: Young AND High Debt -> High Risk Profile
if 'Is_Young' in X.columns and 'Is_High_Debt' in X.columns:
    X['Young_High_Debt'] = X['Is_Young'] * X['Is_High_Debt']

# Interaction: High Income AND High Assets -> Stable Profile
if 'Is_High_Income' in X.columns and 'A15' in X.columns:
    # Use a threshold for 'High Assets' (e.g., > 1000, given median 2, max 1e5)
    X['Is_High_Assets'] = (X['A15'] > 1000).astype(int)
    X['Stable_Profile'] = X['Is_High_Income'] * X['Is_High_Assets']
else:
    # If A15 is not present or Is_High_Income not created, ensure consistency
    if 'Is_High_Income' not in X.columns and 'A14' in X.columns:
        X['Is_High_Income'] = (X['A14'] > 500).astype(int)
    if 'A15' in X.columns:
        X['Is_High_Assets'] = (X['A15'] > 1000).astype(int)
        X['Stable_Profile'] = X['Is_High_Income'] * X['Is_High_Assets']
    else:
        X['Stable_Profile'] = 0

# 2. Update Column Lists to Include Derived Features
# We must ensure the new derived numerical columns are included in the numerical pipeline.

# Re-evaluate numerical and categorical columns based on the updated X
# Keep the original specified lists and append the new derived features

# Derived features are all numerical by construction
new_numerical_features = [
    'A3_per_A2', 'A14_per_A2', 'A11_per_A8', 'A15_per_A14', 'A11_per_A15',
    'Is_Young', 'Is_High_Income', 'Is_High_Debt', 'Young_High_Debt', 'Is_High_Assets', 'Stable_Profile'
]

# Add to numerical_cols if they exist in X
existing_numerical = numerical_cols.copy()
for col in new_numerical_features:
    if col in X.columns and col not in existing_numerical:
        existing_numerical.append(col)

numerical_cols = existing_numerical

# Categorical columns remain the same (A1, A4, A5, A6, A7, A9, A10, A12, A13)
# Ensure they are still correct
categorical_cols = [col for col in categorical_cols if col in X.columns]

# 3. Define Preprocessing Pipelines

# Numerical Pipeline: Impute -> Scale
# Using SimpleImputer with median for robustness against outliers, as per requirements.
num_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler())
])

# Categorical Pipeline: Impute -> Encode
# Using SimpleImputer with most_frequent (mode) as per requirements.
# OneHotEncoder with min_frequency to handle rare categories.
if categorical_cols:
    cat_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', min_frequency=0.05))
    ])
else:
    cat_pipeline = 'drop'

preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_pipeline, numerical_cols),
        ('cat', cat_pipeline, categorical_cols)
    ]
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
from sklearn.linear_model import LogisticRegression
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Build the full model pipeline
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced', solver='lbfgs', random_state=42))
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
if len(y) != 552 or _guard_counts != [243, 309]:
    raise RuntimeError(
        "ZMIANA ZADANIA: po wczytaniu danych jest " + str(len(y)) + " wierszy i liczności klas "
        + str(_guard_counts) + ", a dane wejściowe mają 552 wierszy i liczności [243, 309]. "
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
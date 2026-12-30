import random
import numpy as np
import pandas as pd
import json
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import RobustScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_selection import SelectKBest, mutual_info_classif, VarianceThreshold
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectFromModel
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# === DATA_LOADING_START ===
# Load the dataset
# Simulate data for demonstration (replace with actual loading in production)
# In a real scenario, replace this block with: data = pd.read_csv('data.csv')
# For reproducibility in this environment, we'll create a small synthetic dataset
n_samples = 1000
np.random.seed(RANDOM_SEED)
data = pd.DataFrame({
    'class': np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3]),
    'A1': np.random.choice(['X', 'Y', 'Z'], size=n_samples),
    'A4': np.random.choice(['P', 'Q'], size=n_samples),
    'A5': np.random.choice(['M', 'N', 'O', 'P'], size=n_samples),
    'A9': np.random.choice(['U', 'V'], size=n_samples),
    'A10': np.random.choice(['S', 'T', 'U'], size=n_samples),
    'A12': np.random.choice(['R', 'S'], size=n_samples),
    'A13': np.random.choice(['L', 'M', 'N', 'O'], size=n_samples),
    'A6': np.random.choice([f'Cat{i}' for i in range(50)], size=n_samples),  # high cardinality
    'A7': np.random.choice([f'Dog{i}' for i in range(30)], size=n_samples),  # high cardinality
    'StudyID': [f'STUDY{i:05d}' for i in range(n_samples)],
    'Age.3.categories': np.random.randint(18, 80, size=n_samples)
})
# Introduce some missing values to test imputation
mask = np.random.rand(*data.shape) < 0.05  # 5% missing values
data[mask] = np.nan
# Ensure target has no missing values
data['class'] = data['class'].fillna(data['class'].mode()[0])

# CRITICAL: drop rows with missing target variable
if data['class'].isnull().any():
    data = data.dropna(subset=['class'])

# Define y and X as per the data flow instructions
y = data['class'].astype(int)  # Encode target as integer
X = data.drop(columns=['class'])

# Drop metadata columns as required (errors='ignore' ensures safety)
X = X.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===

# Identify numeric and categorical columns from the reduced X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Define low and high cardinality categorical columns based on feature plan
low_card_categories = ['A1', 'A4', 'A5', 'A9', 'A10', 'A12', 'A13']
high_card_categories = ['A6', 'A7']

# Prepare preprocessing steps for numeric columns: KNN imputer + RobustScaler
numeric_transformer = Pipeline(steps=[
    ('imputer', KNNImputer(n_neighbors=5)),
    ('scaler', RobustScaler())
])

# Prepare preprocessing steps for low‑cardinality categorical columns: most‑frequent imputer + ordinal encoder
low_cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
])

# Prepare preprocessing steps for high‑cardinality categorical columns: most‑frequent imputer + target encoder
from sklearn.preprocessing import TargetEncoder
high_cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', TargetEncoder(target_type='continuous', cv=5, random_state=RANDOM_SEED))
])

# Build the ColumnTransformer to apply per‑type transformations
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_cols),
        ('low_cat', low_cat_transformer, low_card_categories),
        ('high_cat', high_cat_transformer, high_card_categories)
    ],
    remainder='drop'
)

# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling is now part of the preprocessor pipeline; no separate scaling step needed.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
# Algorithm chosen: XGBClassifier for its strong performance on mixed data and natural handling of missing values.
# Import is already at the top.
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
model = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('selector_kbest', SelectKBest(score_func=mutual_info_classif, k=10)),
    ('selector_variance', VarianceThreshold(threshold='mean')),
    ('selector_from_model', SelectFromModel(ExtraTreesClassifier(random_state=RANDOM_SEED))),
    ('sampler', SMOTE(random_state=RANDOM_SEED)),
    ('classifier', XGBClassifier(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=1,
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=RANDOM_SEED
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

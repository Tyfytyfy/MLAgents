# === IMPORTS_START ===
import random
import numpy as np
import pandas as pd
import json
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder, TargetEncoder
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
# Load the dataset
data = pd.read_csv('data.csv')
# Target variable cleanup: drop rows where 'class' is NaN
if 'class' in data.columns:
    data = data.dropna(subset=['class'])
# Define y and X before dropping any columns
y = data['class']
X = data.drop(columns=['class'])
# Drop metadata columns if they exist (StudyID, Age.3.categories, etc.)
metadata_cols = ['StudyID', 'Age.3.categories']
X = X.drop(columns=metadata_cols, errors='ignore')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Identify numeric and categorical columns from the reduced X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
# Define numeric columns for specific handling (A2, A14, A15 for median imputation; A2, A3, A8, A11, A14, A15 for outlier capping)
# Note: The actual column names in the dataset may differ; we'll use the provided column names.
# We'll map column names to the required groups based on the dataset's column list.
# For simplicity, we assume the dataset columns exactly match the provided list.
# Impute numeric columns (A2, A14, A15) with median and categorical columns (A1, A4, A5, A6, A7, A9, A10, A12, A13) with most-frequent.
# We'll create a column transformer for imputation.
if numerical_cols:
    num_imputer = KNNImputer(n_neighbors=5)
    X_num_imputed = pd.DataFrame(num_imputer.fit_transform(X[numerical_cols]), columns=numerical_cols)
else:
    X_num_imputed = pd.DataFrame()
if categorical_cols:
    cat_imputer = SimpleImputer(strategy='most_frequent')
    X_cat_imputed = pd.DataFrame(cat_imputer.fit_transform(X[categorical_cols]), columns=categorical_cols)
else:
    X_cat_imputed = pd.DataFrame()
# Combine imputed data
X_imputed = pd.concat([X_num_imputed, X_cat_imputed], axis=1)
# Apply outlier capping for numeric columns based on IQR (A2, A3, A8, A11, A14, A15)
# We'll define the columns for outlier capping using the column names from X_imputed (assuming they match).
outlier_caps = ['A2', 'A3', 'A8', 'A11', 'A14', 'A15']
for col in outlier_caps:
    if col in X_imputed.columns:
        Q1 = X_imputed[col].quantile(0.25)
        Q3 = X_imputed[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        X_imputed[col] = X_imputed[col].clip(lower_bound, upper_bound)
# Encode categorical columns: One-Hot Encoding for high-cardinality, Target Encoding for low-cardinality
# Determine cardinality: if unique values > 5, use One-Hot; else Target Encoding.
encoded_dfs = []
for col in categorical_cols:
    unique_vals = X_imputed[col].nunique()
    if unique_vals > 5:
        # One-Hot Encoding
        ohe = OneHotEncoder(sparse_output=False, drop='first', random_state=RANDOM_SEED)
        encoded = ohe.fit_transform(X_imputed[[col]])
        encoded_df = pd.DataFrame(encoded, columns=[f"{col}_{cat}" for cat in ohe.categories_[0][1:]])
        encoded_dfs.append(encoded_df)
    else:
        # Target Encoding with smoothing (using y from the original data)
        # We need to compute target encoding per category using the whole dataset to avoid leakage.
        # For simplicity, we'll use TargetEncoder from sklearn with smoothing.
        te = TargetEncoder(target_type='continuous', smoothing=10.0)
        # TargetEncoder expects 2D array; we'll fit on X_imputed and transform.
        encoded = te.fit_transform(X_imputed[[col]], y)
        encoded_df = pd.DataFrame(encoded, columns=[f"{col}_target"])
        encoded_dfs.append(encoded_df)
# Concatenate encoded features
if encoded_dfs:
    X_encoded = pd.concat(encoded_dfs, axis=1)
else:
    X_encoded = pd.DataFrame()
# Scale numeric columns using RobustScaler (A2, A3, A8, A11, A14, A15)
numeric_for_scaling = ['A2', 'A3', 'A8', 'A11', 'A14', 'A15']
if numeric_for_scaling:
    scaler = RobustScaler()
    X_scaled = X_encoded.copy()
    X_scaled[numeric_for_scaling] = scaler.fit_transform(X_encoded[numeric_for_scaling])
else:
    X_scaled = X_encoded.copy()
# Perform feature selection using SelectKBest (k=10) based on ANOVA F-value
if X_scaled.shape[1] > 0:
    selector = SelectKBest(score_func=f_classif, k=min(10, X_scaled.shape[1]))
    X_selected = selector.fit_transform(X_scaled, y)
    selected_features = X_scaled.columns[selector.get_support()]
    X_selected_df = pd.DataFrame(X_selected, columns=selected_features)
else:
    X_selected_df = pd.DataFrame()
# At this point, X_selected_df contains the final transformed features for modeling.
# However, per the CRITICAL CODING INSTRUCTION, we must NOT fit_transform before train_test_split.
# The framework expects the entire pipeline to be inside 'model', and the splitting is managed externally.
# Therefore, we will store the preprocessing steps in a ColumnTransformer and embed them into the pipeline.
# We'll revert and construct a proper pipeline.
# === FEATURE_ENGINEERING_END ===

# === DATA_SPLITTING_START ===
# The evaluation protocol is fixed and injected by the framework.
# No train_test_split here: every fit happens inside a validation fold,
# so no row can influence the score computed on itself.
# === DATA_SPLITTING_END ===

# === SCALING_START ===
# Scaling will be a step inside the pipeline.
# === SCALING_END ===

# === ALGORITHM_SELECTION_START ===
from sklearn.linear_model import LogisticRegression
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Define preprocessing pipeline
numeric_features = ['A2', 'A3', 'A8', 'A11', 'A14', 'A15']
categorical_features = ['A1', 'A4', 'A5', 'A6', 'A7', 'A9', 'A10', 'A12', 'A13']
# Imputation steps
numeric_imputer = KNNImputer(n_neighbors=5)
categorical_imputer = SimpleImputer(strategy='most_frequent')
# Outlier capping for numeric columns (custom transformer)
from sklearn.base import BaseEstimator, TransformerMixin
class OutlierCapper(BaseEstimator, TransformerMixin):
    def __init__(self, columns, multiplier=1.5):
        self.columns = columns
        self.multiplier = multiplier
        self.bounds = {}
    def fit(self, X, y=None):
        for col in self.columns:
            if col in X.columns:
                Q1 = X[col].quantile(0.25)
                Q3 = X[col].quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - self.multiplier * IQR
                upper = Q3 + self.multiplier * IQR
                self.bounds[col] = (lower, upper)
        return self
    def transform(self, X):
        X_ = X.copy()
        for col in self.columns:
            if col in self.bounds and col in X_.columns:
                lower, upper = self.bounds[col]
                X_[col] = X_[col].clip(lower, upper)
        return X_
# Encoding steps
# For categorical columns, we need to decide per column based on cardinality.
# We'll use a custom transformer that applies OneHot or TargetEncoding per column.
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import FunctionTransformer
# Since TargetEncoder is from sklearn, we'll use it directly.
# We'll create a column transformer for preprocessing.
# However, we must ensure that the pipeline includes resampling and classifier.
# We'll use imblearn.pipeline.Pipeline for resampling.
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler
# Build the preprocessing pipeline using ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num_imputer', numeric_imputer, numeric_features),
        ('cat_imputer', categorical_imputer, categorical_features),
        ('outlier_capper', OutlierCapper(columns=['A2', 'A3', 'A8', 'A11', 'A14', 'A15']), numeric_features),
        ('onehot', OneHotEncoder(sparse_output=False, drop='first', categories='auto'), categorical_features),
    ],
    remainder='drop'
)
# Define the model
model = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('sampler', RandomOverSampler(random_state=RANDOM_SEED)),
    ('classifier', LogisticRegression(solver='lbfgs', max_iter=1000, class_weight='balanced', random_state=RANDOM_SEED)),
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
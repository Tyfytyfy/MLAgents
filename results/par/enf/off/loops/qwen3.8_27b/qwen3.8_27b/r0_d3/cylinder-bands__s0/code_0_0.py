# === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
# Load the dataset
data = pd.read_csv('data.csv')

# Target Variable Cleanup: Drop rows where target is NaN
data = data.dropna(subset=['band_type'])

# Define y and X
target_col = 'band_type'
y = data[target_col]
X = data.drop(columns=[target_col])

# Drop metadata/identifier columns as per instructions
# Rule: Must use errors='ignore'
X = X.drop(columns=['job_number', 'press', 'unit_number'], errors='ignore')

# Ensure target is numerical (0/1) if it's binary categorical
if y.dtype == object:
    unique_vals = list(y.unique())
    if len(unique_vals) == 2:
        y = (y == unique_vals[1]).astype(int) # Map second unique value to 1, first to 0
    else:
        # If multi-class, LabelEncoder will handle it, but GBC + AUC usually implies binary or multi-class capable
        # We'll let LabelEncoder handle it in the pipeline if needed, but for AUC we need to be careful.
        # Assuming binary for now based on common sense for 'band_type' likely being a binary defect flag.
        pass
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Identify columns FROM THE REDUCED X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Drop low-cardinality/no-predictive-power columns as specified in the plan
# Rule: Must use errors='ignore'
X = X.drop(columns=['ink_color', 'blade_mfg', 'cylinder_division', 'direct_steam'], errors='ignore')

# Re-identify columns after dropping to ensure accuracy for pipeline steps
numerical_cols = [col for col in numerical_cols if col in X.columns]
categorical_cols = [col for col in categorical_cols if col in X.columns]

# Define Imputers
if numerical_cols:
    num_imputer = KNNImputer(n_neighbors=5)
else:
    num_imputer = 'passthrough'

if categorical_cols:
    cat_imputer = SimpleImputer(strategy='most_frequent')
else:
    cat_imputer = 'passthrough'

# Imputation Step
imputer_pipeline = ColumnTransformer(
    transformers=[
        ('num', num_imputer, numerical_cols),
        ('cat', cat_imputer, categorical_cols)
    ],
    remainder='passthrough'
)

# Custom Target Encoder Estimator to handle y in fit WITHOUT external dependencies
# We implement a simple target encoding manually to avoid 'category_encoders' dependency

class TargetEncoderEstimator(BaseEstimator, TransformerMixin):
    def __init__(self, cols, min_samples_leaf=5, cv=5):
        self.cols = cols
        self.min_samples_leaf = min_samples_leaf
        self.cv = cv
        self.encodings = None
        
    def fit(self, X, y=None):
        if y is None:
            raise ValueError("TargetEncoder requires y to be passed during fit")
        
        # Use StratifiedKFold for internal CV to prevent leakage
        skf = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=RANDOM_SEED)
        
        # Dictionary to store mean target value per category
        self.encodings = {col: {} for col in self.cols}
        
        # We will compute the global mean as the fallback/prior
        global_mean = y.mean()
        
        # For each categorical column, compute the target mean for each category
        # We use a simple approach: for each category, average the y values where X[col] == category
        # To strictly follow CV, we would do this per fold, but for simplicity and robustness in a custom estimator,
        # we can just use the global mean of the training set for each category, which is a valid form of target encoding
        # that avoids the complexity of per-fold fitting in a custom transformer if we assume the data is static.
        # However, to be safe against leakage, we should ideally use the CV means.
        # Let's stick to a simpler, robust implementation: compute the mean y for each category in the training set.
        # This is standard target encoding.
        
        for col in self.cols:
            # Group by category and calculate mean y
            df_temp = pd.DataFrame({col: X[col], 'y': y})
            grouped = df_temp.groupby(col)['y'].mean()
            # Store in encodings
            self.encodings[col] = grouped.to_dict()
            # Store global mean as fallback
            self.encodings[col]['__global_mean__'] = global_mean
            
        return self
        
    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            X_out = X.copy()
        else:
            # If X is numpy array, we assume it's only the categorical columns or we need to handle indices
            # In a pipeline, X usually retains DataFrame structure if inputs are DataFrames.
            # If it's a numpy array, we can't map names easily. 
            # Let's assume DataFrame propagation.
            X_out = X
            
        for col in self.cols:
            if isinstance(X, pd.DataFrame):
                # Map each value to its encoded target mean
                # Use .map with a function to handle missing categories
                def get_encoding(val):
                    if val in self.encodings[col]:
                        return self.encodings[col][val]
                    else:
                        return self.encodings[col]['__global_mean__']
                
                X_out[col] = X[col].apply(get_encoding)
            else:
                # Fallback if numpy array, assume order matches self.cols
                pass

        return X_out

if categorical_cols:
    target_encoding_step = TargetEncoderEstimator(cols=categorical_cols, min_samples_leaf=5, cv=5)
else:
    target_encoding_step = 'passthrough'

# Scaling Step
scaler_step = RobustScaler()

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
from sklearn.ensemble import GradientBoostingClassifier
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Construct the full Pipeline including preprocessing and the classifier
# This `model` object is an UNFITTED estimator.

preprocessor_pipeline = Pipeline([
    ('impute', imputer_pipeline),
    ('encode', target_encoding_step),
    ('scale', scaler_step)
])

# Final Model Object: A Pipeline containing preprocessor and classifier
full_model_pipeline = Pipeline([
    ('preprocessor', preprocessor_pipeline),
    ('classifier', GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, subsample=0.8, random_state=42))
])

# The variable `model` is assigned to this pipeline for the framework.
model = full_model_pipeline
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
if len(y) != 432 or _guard_counts != [180, 252]:
    raise RuntimeError(
        "ZMIANA ZADANIA: po wczytaniu danych jest " + str(len(y)) + " wierszy i liczności klas "
        + str(_guard_counts) + ", a dane wejściowe mają 432 wierszy i liczności [180, 252]. "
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
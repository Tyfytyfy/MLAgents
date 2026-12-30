# === IMPORTS_START ===
import random
import numpy as np
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

import pandas as pd
import json
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')
y = data['Class']
X = data.drop(columns=['Class'])

# Identify rare categorical values (D, N, S) appearing in fewer than 5 instances across all attributes.
rare_values = ['D', 'N', 'S']

# Replace rare categorical values (D, N, S) with a common rare category token (e.g., 'Rare') or map them to the most frequent base in that specific column to reduce dimensionality and noise.
# We will map them to 'Rare' to keep the structure simple and reduce unique categories.
for col in X.columns:
    if X[col].dtype == 'object':
        # Identify rare values in this column
        value_counts = X[col].value_counts()
        rare_in_col = [v for v in value_counts.index if v in rare_values or value_counts[v] < 5]
        if len(rare_in_col) > 0:
            X[col] = X[col].replace(rare_in_col, 'Rare')

# Drop the original categorical columns after encoding (handled inside pipeline via OneHotEncoder drop_original_feature logic if supported, or we just drop non-encoded cols if we did it manually - but we are using Pipeline)
# The requirement says 'Drop the original categorical columns after encoding.' In a Pipeline, OneHotEncoder handles this by default if drop_original_feature is set, or we just let the pipeline handle it. 
# Actually, OneHotEncoder in recent sklearn versions has `drop_original_feature` parameter? No, it just returns the encoded features. 
# We will rely on the OneHotEncoder to output only the new features. 
# Ensure the resulting numerical matrix is compatible with tree-based models.
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# The feature engineering is encapsulated in the Pipeline to ensure no data leakage.
# We define the preprocessing steps here to be used in the model definition.

# Identify columns FROM THE REDUCED X:
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()

# Preprocessor steps
# 1. One-Hot Encoding to all 60 attributes to convert categorical data into binary indicators.
# We assume all columns are categorical based on the profile, but we use robust selection.
# If there are numerical columns, we might need a ColumnTransformer, but the profile says "60 categorical attributes".
# To be safe and follow the "One-Hot Encoding to all 60 attributes" instruction, we will apply OneHotEncoder to all columns assuming they are treated as categorical or convert all to string then encode.
# However, standard practice is to handle numerics separately. Given the strong instruction "One-Hot Encoding to all 60 attributes", we will convert all to string and then One-Hot Encode.

# Let's create a simple preprocessor that converts all to string and then One-Hot Encodes.
# This is a bit inefficient for large data but safe for the constraint.
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

# Since we identified rare values already, we just need to encode.
# We will use a ColumnTransformer to handle both potential numeric and object columns, but force encoding on all.
# Actually, simpler: since all are categorical, we can just use OneHotEncoder on the whole X.
# But X might have mixed types if any column is numeric. The profile says "60 categorical attributes".
# Let's assume all are categorical. 

preprocessor = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# Note: The requirement says "Drop the original categorical columns after encoding." 
# OneHotEncoder outputs a new matrix with new column names. The original columns are effectively dropped from the training input to the classifier.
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
from sklearn.base import ClassifierMixin, BaseEstimator
from sklearn.model_selection import cross_val_predict
import numpy as np
import warnings

class Wrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None, n_folds_tuning=3, random_state=42):
        self.estimator = estimator
        self.n_folds_tuning = n_folds_tuning
        self.random_state = random_state

    def fit(self, X, y):
        # 1. Get the classes from y
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        
        # 2. Tune decision rule using out-of-fold predictions on training data
        # We use cross_val_predict with method='predict_proba' to get OOF probabilities
        # This ensures no row scores itself during the tuning phase.
        try:
            # Use a small number of folds for tuning to keep it fast but robust
            # StratifiedKFold is better for imbalanced classes
            from sklearn.model_selection import StratifiedKFold
            skf = StratifiedKFold(n_splits=self.n_folds_tuning, shuffle=True, random_state=self.random_state)
            
            # Get OOF probabilities
            # Note: cross_val_predict returns shape (n_samples, n_classes)
            oof_proba = cross_val_predict(
                self.estimator, 
                X, 
                y, 
                cv=skf, 
                method='predict_proba', 
                n_jobs=-1
            )
            
            # We want to find multiplicative weights for each class that maximize accuracy
            # w_c is the weight for class c
            # score = sum(w_c * proba_c) -> argmax
            
            # Simple grid search over relative weights
            # We fix one class weight to 1.0 (e.g., the first one) to handle scale invariance
            # And search for the others in a small range.
            
            best_acc = -1
            best_weights = np.ones(n_classes)
            
            # Define a small grid for weights
            # Range: 0.5 to 1.5 with steps of 0.1
            weight_options = np.arange(0.5, 1.51, 0.1)
            
            # If n_classes is 3, we have 2 free parameters. 11*11 = 121 combinations. Fast.
            # If n_classes is 2, we have 1 free parameter. 11 combinations.
            
            if n_classes == 2:
                for w1 in weight_options:
                    weights = np.array([1.0, w1])
                    weighted_scores = oof_proba * weights
                    preds = np.argmax(weighted_scores, axis=1)
                    acc = np.mean(preds == y)
                    if acc > best_acc:
                        best_acc = acc
                        best_weights = weights.copy()
                        
            elif n_classes == 3:
                for w2 in weight_options:
                    for w3 in weight_options:
                        weights = np.array([1.0, w2, w3])
                        weighted_scores = oof_proba * weights
                        preds = np.argmax(weighted_scores, axis=1)
                        acc = np.mean(preds == y)
                        if acc > best_acc:
                            best_acc = acc
                            best_weights = weights.copy()

            else:
                # Fallback for more classes: simple logit adjustment or just equal weights
                # For simplicity and speed, we stick to equal weights if >3 classes
                best_weights = np.ones(n_classes)

            self.weights_ = best_weights

        except Exception as e:
            # If tuning fails, fallback to equal weights
            print(f"Warning: Tuning failed {e}, using equal weights.")
            self.weights_ = np.ones(n_classes)

        # 3. Fit the underlying estimator on ALL data
        # We need to clone the estimator to ensure it's fresh, although sklearn usually handles this
        # inside cross_val_predict, but here we are fitting the final model.
        from sklearn.base import clone
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y)
        return self

    def predict_proba(self, X):
        proba = self.estimator_.predict_proba(X)
        # Apply the tuned weights
        weighted_proba = proba * self.weights_
        # Renormalize to sum to 1 for valid probability distribution
        row_sums = weighted_proba.sum(axis=1, keepdims=True)
        # Avoid division by zero
        row_sums[row_sums == 0] = 1
        weighted_proba = weighted_proba / row_sums
        return weighted_proba

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def get_params(self, deep=True):
        from sklearn.base import get_params
        return get_params(self.__class__, self, deep)

    def set_params(self, **params):
        from sklearn.base import set_params
        return set_params(self, **params)
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer

preprocessor = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

base_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_split=5, min_samples_leaf=2, n_jobs=-1, random_state=42))
])

model = Wrapper(estimator=base_pipeline, n_folds_tuning=3, random_state=42)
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
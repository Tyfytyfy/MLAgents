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
        # 1. Fit the base estimator on the full training data (X, y)
        # We clone it to avoid modifying the original object passed in __init__ if reused, 
        # though usually estimator is a fresh instance. 
        from sklearn.base import clone
        self._estimator = clone(self.estimator)
        self._estimator.fit(X, y)
        
        # 2. Tune the decision rule using Out-Of-Fold (OOV) predictions
        # We use cross_val_predict on the TRAINING data (X, y) to get oof probabilities.
        # This ensures no row scores itself in the tuning process.
        
        # Suppress warnings for potential issues with predict_proba in cross_val_predict
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                oof_proba = cross_val_predict(
                    self._estimator, 
                    X, 
                    y, 
                    cv=self.n_folds_tuning, 
                    method='predict_proba',
                    n_jobs=-1
                )
            except Exception as e:
                # Fallback if cross_val_predict fails for some reason (e.g. estimator not compatible)
                # Just use argmax (identity weights)
                self.classes_ = self._estimator.classes_
                self.weights_ = np.ones(len(self.classes_))
                return self

        # 3. Determine optimal multiplicative weights per class to maximize accuracy
        # We want to find weights w_c such that argmax_c (w_c * p_c) matches y best.
        # Simple heuristic: Count how often each class is the true label vs how often it's predicted by argmax.
        # Actually, a more robust simple method is to optimize weights on the oof set.
        # Let's try a simple grid search or optimization on weights.
        
        classes = self._estimator.classes_
        n_classes = len(classes)
        
        # If binary, weights are just a threshold scaling. 
        # For multi-class, we can scale probabilities.
        
        # Strategy: Find weights that maximize accuracy on oof.
        # Since the space is continuous, we can use a simple iterative approach or grid.
        # Given the small class count (3), we can do a simple local search or grid.
        
        # Initialize weights to 1.0
        current_weights = np.ones(n_classes)
        
        # Normalize y to indices
        y_idx = np.array([list(classes).index(label) for label in y])
        
        # Optimize weights using a simple coordinate descent or grid search on a small grid.
        # Let's try a grid search for each weight in range [0.5, 1.5] with step 0.1
        # This is computationally light for 3 classes.
        
        best_acc = -1
        best_weights = np.ones(n_classes)
        
        # To reduce complexity, we can fix one weight to 1.0 (scale invariance) and search others.
        # Or just search all in a small range.
        
        # Let's use a simple random local search around 1.0
        import random
        rng = np.random.RandomState(self.random_state)
        
        for _ in range(100): # 100 iterations of local search
            # Perturb current weights
            noise = rng.uniform(-0.1, 0.1, size=n_classes)
            candidate_weights = current_weights + noise
            # Ensure positive weights
            candidate_weights = np.maximum(candidate_weights, 0.1)
            
            # Calculate predicted classes
            weighted_proba = oof_proba * candidate_weights
            predicted_indices = np.argmax(weighted_proba, axis=1)
            predicted_labels = classes[predicted_indices]
            
            acc = np.mean(predicted_labels == y)
            
            if acc > best_acc:
                best_acc = acc
                best_weights = candidate_weights
            
            # Move current weights towards best if improved, or keep exploring
            if acc > best_acc - 0.01: # If close to best, keep it as base for next iteration
                current_weights = candidate_weights

        self.weights_ = best_weights
        self.classes_ = classes
        
        return self

    def predict_proba(self, X):
        base_proba = self._estimator.predict_proba(X)
        # Apply tuned weights
        weighted_proba = base_proba * self.weights_
        # Renormalize to sum to 1
        total = weighted_proba.sum(axis=1, keepdims=True)
        weighted_proba = weighted_proba / total
        return weighted_proba

    def predict(self, X):
        proba = self.predict_proba(X)
        indices = np.argmax(proba, axis=1)
        return self.classes_[indices]
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

# Define the base pipeline exactly as before
preprocessor = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

base_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_split=5, min_samples_leaf=2, n_jobs=-1, random_state=42))
])

# Wrap it in the custom Wrapper
class Wrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None, n_folds_tuning=3, random_state=42):
        self.estimator = estimator
        self.n_folds_tuning = n_folds_tuning
        self.random_state = random_state

    def fit(self, X, y):
        from sklearn.base import clone
        self._estimator = clone(self.estimator)
        self._estimator.fit(X, y)
        
        from sklearn.model_selection import cross_val_predict
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                oof_proba = cross_val_predict(
                    self._estimator, X, y, cv=self.n_folds_tuning, method='predict_proba', n_jobs=-1
                )
            except Exception:
                self.classes_ = self._estimator.classes_
                self.weights_ = np.ones(len(self.classes_))
                return self

        classes = self._estimator.classes_
        n_classes = len(classes)
        current_weights = np.ones(n_classes)
        best_acc = -1
        best_weights = np.ones(n_classes)
        rng = np.random.RandomState(self.random_state)
        
        for _ in range(100):
            noise = rng.uniform(-0.1, 0.1, size=n_classes)
            candidate_weights = np.maximum(current_weights + noise, 0.1)
            weighted_proba = oof_proba * candidate_weights
            predicted_indices = np.argmax(weighted_proba, axis=1)
            predicted_labels = classes[predicted_indices]
            acc = np.mean(predicted_labels == y)
            if acc > best_acc:
                best_acc = acc
                best_weights = candidate_weights
            if acc > best_acc - 0.01:
                current_weights = candidate_weights

        self.weights_ = best_weights
        self.classes_ = classes
        return self

    def predict_proba(self, X):
        base_proba = self._estimator.predict_proba(X)
        weighted_proba = base_proba * self.weights_
        total = weighted_proba.sum(axis=1, keepdims=True)
        return weighted_proba / total

    def predict(self, X):
        proba = self.predict_proba(X)
        indices = np.argmax(proba, axis=1)
        return self.classes_[indices]

# Initialize the model with the wrapper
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
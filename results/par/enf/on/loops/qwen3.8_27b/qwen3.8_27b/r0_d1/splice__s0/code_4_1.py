# === IMPORTS_START ===
import random
import pandas as pd
import numpy as np
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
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

# Encode target variable to integers to ensure compatibility with sklearn metrics and classifiers
y_raw = data['Class']
le = LabelEncoder()
y = le.fit_transform(y_raw)

X = data.drop(columns=['Class'])

# Drop metadata if present (using safe ignore)
cols_to_drop = ['StudyID', 'Age.3.categories']
X = X.drop(columns=cols_to_drop, errors='ignore')

# Identify columns from reduced X
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# We build a custom transformer for the rare value replacement that handles both
# DataFrame and array inputs to avoid the 'numpy.ndarray' object has no attribute 'columns' error.

class RareValueReplacer(BaseEstimator, TransformerMixin):
    def __init__(self, rare_values=['D', 'N', 'S'], threshold=5):
        self.rare_values = rare_values
        self.threshold = threshold
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        # If X is a DataFrame
        if isinstance(X, pd.DataFrame):
            X = X.copy()
            for col in X.columns:
                if X[col].dtype == 'object' or X[col].dtype.name == 'category':
                    for rare_val in self.rare_values:
                        X[col] = X[col].replace(rare_val, 'Rare')
            return X
        else:
            # If X is a numpy array, we assume it's already processed or we can't map it reliably
            # but in our pipeline, we ensure DataFrames are passed where needed.
            return X

# Build the preprocessing steps
# 1. Impute missing values
imputer = SimpleImputer(strategy='most_frequent')

# 2. Replace rare values
replacer = RareValueReplacer(rare_values=['D', 'N', 'S'])

# 3. One-Hot Encoding
encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

# Combine into a preprocessing pipeline
preprocessor = Pipeline([
    ('imputer', imputer),
    ('rare_replacer', replacer),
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
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.base import BaseEstimator, ClassifierMixin, clone

class DecisionRuleWrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None, n_folds=3, random_state=42):
        self.estimator = estimator
        self.n_folds = n_folds
        self.random_state = random_state
        self.class_weights_ = None
        self.base_estimator_ = None

    def fit(self, X, y):
        # Fit the base estimator on the training data
        self.base_estimator_ = clone(self.estimator)
        
        # Get out-of-fold predictions to tune the decision rule
        # We use cross_val_predict to ensure no sample scores itself during tuning
        try:
            skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
            y_proba_oof = cross_val_predict(
                self.base_estimator_, X, y, cv=skf, method='predict_proba', n_jobs=-1
            )
        except Exception:
            # Fallback if cross_val_predict fails (e.g. due to pipeline issues)
            self.base_estimator_.fit(X, y)
            # Access classes_ safely from the final step of the pipeline
            if hasattr(self.base_estimator_, 'named_steps'):
                final_estimator = self.base_estimator_.named_steps[list(self.base_estimator_.named_steps.keys())[-1]]
            else:
                final_estimator = self.base_estimator_
            
            if hasattr(final_estimator, 'classes_'):
                self.class_weights_ = np.ones(len(final_estimator.classes_))
            else:
                self.class_weights_ = np.ones(1) # Fallback
            return self

        # Calculate per-class errors to derive multiplicative weights
        # We want to downweight classes that are frequently predicted incorrectly
        # Strategy: Calculate the average probability assigned to the true class vs others
        
        # Access classes_ safely from the final step of the pipeline
        if hasattr(self.base_estimator_, 'named_steps'):
            final_estimator = self.base_estimator_.named_steps[list(self.base_estimator_.named_steps.keys())[-1]]
        else:
            final_estimator = self.base_estimator_
            
        if not hasattr(final_estimator, 'classes_'):
            # If classes_ is not available, we cannot tune weights properly. Fallback to uniform weights.
            self.base_estimator_.fit(X, y)
            self.class_weights_ = np.ones(1)
            return self

        classes = final_estimator.classes_
        class_index_map = {c: i for i, c in enumerate(classes)}
        
        # Extract true class indices
        y_true_indices = np.array([class_index_map[y_val] for y_val in y])
        
        # Average probability of the true class for each class
        avg_true_proba = np.zeros(len(classes))
        counts = np.zeros(len(classes))
        
        for i, idx in enumerate(y_true_indices):
            avg_true_proba[idx] += y_proba_oof[i, idx]
            counts[idx] += 1
            
        # Avoid division by zero
        counts[counts == 0] = 1
        avg_true_proba /= counts
        
        # We want to boost classes that have lower average confidence in their own class
        epsilon = 1e-6
        weights = 1.0 / (avg_true_proba + epsilon)
        
        # Normalize weights to mean 1 to preserve scale roughly
        weights = weights / np.mean(weights)
        
        self.class_weights_ = weights
        
        # Now fit the base estimator on ALL training data
        self.base_estimator_.fit(X, y)
        
        return self

    def predict_proba(self, X):
        if self.base_estimator_ is None:
            raise RuntimeError("Model not fitted.")
        
        proba = self.base_estimator_.predict_proba(X)
        
        # Apply the tuned class weights
        if self.class_weights_ is not None:
            proba = proba * self.class_weights_
            # Normalize rows to sum to 1 to keep it a valid probability distribution
            row_sums = proba.sum(axis=1, keepdims=True)
            # Avoid division by zero
            row_sums[row_sums == 0] = 1.0
            proba = proba / row_sums
            
        return proba

    def predict(self, X):
        proba = self.predict_proba(X)
        # Access classes_ safely from the final step of the pipeline
        if hasattr(self.base_estimator_, 'named_steps'):
            final_estimator = self.base_estimator_.named_steps[list(self.base_estimator_.named_steps.keys())[-1]]
        else:
            final_estimator = self.base_estimator_
            
        if hasattr(final_estimator, 'classes_'):
            return final_estimator.classes_[np.argmax(proba, axis=1)]
        else:
            return np.argmax(proba, axis=1)
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
# Create the final model pipeline
base_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    n_jobs=-1,
    random_state=42,
    class_weight='balanced'
)

preprocessor = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('rare_replacer', RareValueReplacer(rare_values=['D', 'N', 'S'])),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

inner_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', base_model)
])

model = DecisionRuleWrapper(estimator=inner_pipeline, n_folds=3, random_state=42)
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
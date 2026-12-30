# === IMPORTS_START ===
import random
import numpy as np
import pandas as pd
import json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')
# Verify no missing values (confirmed by profile, but safe check)
if data.isnull().any().any():
    data = data.fillna(0)

# Encode target variable 'Class' from strings ('c0', 'c1') to binary integers (0, 1)
# Map c0 -> 0, c1 -> 1
class_mapping = {'c0': 0, 'c1': 1}
if 'Class' in data.columns:
    data['Class'] = data['Class'].map(class_mapping)
    # If any unmapped values remain, fill with 0 (should not happen per profile)
    data['Class'] = data['Class'].fillna(0).astype(int)

# Define X and y
y = data['Class']
X = data.drop(columns=['Class'])

# Drop metadata columns if they exist (based on instructions, though profile says only V1-V41 and Class)
# The instruction says: X = X.drop(columns=['StudyID', 'Age.3.categories', ...], errors='ignore')
# We will drop the specific low-variance features and any potential metadata columns.
metadata_cols_to_drop = ['StudyID', 'Age.3.categories', 'Age.1', 'Age.2', 'Age.3', 'Age.4', 'Age.5', 'Age.6', 'Age.7', 'Age.8', 'Age.9', 'Age.10', 'Age.11', 'Age.12', 'Age.13', 'Age.14', 'Age.15', 'Age.16', 'Age.17', 'Age.18', 'Age.19', 'Age.20', 'Age.21', 'Age.22', 'Age.23', 'Age.24', 'Age.25', 'Age.26', 'Age.27', 'Age.28', 'Age.29', 'Age.30']
X = X.drop(columns=metadata_cols_to_drop, errors='ignore')
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Identify and drop low-variance features as specified
low_variance_features = ['V4', 'V6', 'V19', 'V20', 'V21', 'V24', 'V25', 'V26', 'V29', 'V32', 'V40', 'V41']
X = X.drop(columns=low_variance_features, errors='ignore')

# Ensure X only contains numerical features
cols_to_keep = [col for col in X.columns if pd.api.types.is_numeric_dtype(X[col])]
X = X[cols_to_keep]

# If X is empty or has no columns, raise an error
if X.empty:
    raise ValueError("X is empty after feature engineering.")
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

class AdaptiveThresholdWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator=None):
        self.estimator = estimator

    def _get_oof_proba(self, X, y, n_splits=3):
        """
        Generate out-of-fold probabilities for the training data.
        This ensures no sample is used to predict its own probability during the tuning phase.
        """
        # Ensure the estimator is a Pipeline or has predict_proba
        if not hasattr(self.estimator, 'predict_proba'):
            raise AttributeError("Estimator must support predict_proba")
            
        # Use cross_val_predict to get OOF predictions
        # n_splits=3 as per requirement
        # average='macro' is not applicable for binary, we just take column 1
        oof_proba = cross_val_predict(
            self.estimator, 
            X, 
            y, 
            cv=n_splits,
            method='predict_proba'
        )
        
        # For binary classification, oof_proba shape is (n_samples, 2)
        # We want the probability of the positive class (class 1)
        if oof_proba.ndim == 2 and oof_proba.shape[1] == 2:
            return oof_proba[:, 1]
        else:
            # Fallback for multiclass or unexpected shape (should not happen for binary)
            return oof_proba

    def _tune_threshold(self, oof_proba, y):
        """
        Find the optimal threshold that maximizes F1-score or minimizes errors.
        We will scan a range of thresholds to find the one that yields the best accuracy/F1.
        """
        from sklearn.metrics import f1_score, accuracy_score
        
        # Generate a fine grid of thresholds
        # Probabilities are between 0 and 1
        thresholds = np.linspace(0.1, 0.9, 90)
        
        best_threshold = 0.5
        best_score = -1
        
        for thresh in thresholds:
            preds = (oof_proba >= thresh).astype(int)
            # Use F1 score as a robust metric for imbalanced classes, or accuracy.
            # The prompt mentions recall issues, F1 is a good balance.
            score = f1_score(y, preds, average='weighted', zero_division=0)
            if score > best_score:
                best_score = score
                best_threshold = thresh
                
        return best_threshold

    def fit(self, X, y):
        # 1. Tune the decision rule on OUT-OF-FOLD predictions of the training data
        # We need to use the estimator passed in __init__ for this tuning phase.
        # Note: cross_val_predict fits clones internally, so self.estimator remains unfitted until step 2.
        oof_proba = self._get_oof_proba(X, y, n_splits=3)
        self.threshold_ = self._tune_threshold(oof_proba, y)
        
        # 2. Fit a clone of the estimator on all of X
        # cross_val_predict already used clones for OOF, so we now fit the actual estimator object provided
        # on the full training set to finalize the model parameters.
        self.estimator.fit(X, y)
        return self

    def predict_proba(self, X):
        # Get probabilities from the fitted estimator
        proba = self.estimator.predict_proba(X)
        return proba

    def predict(self, X):
        # Use the tuned threshold on the probability of the positive class
        proba = self.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] == 2:
            pos_proba = proba[:, 1]
        else:
            pos_proba = proba
            
        preds = (pos_proba >= self.threshold_).astype(int)
        return preds

    def get_params(self, deep=True):
        return {'estimator': self.estimator}

    def set_params(self, **params):
        if 'estimator' in params:
            self.estimator = params['estimator']
        return self
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Build the pipeline with StandardScaler and LogisticRegression
# Use class_weight='balanced' to address moderate class imbalance
base_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(max_iter=1000, C=1.0, solver='lbfgs', class_weight='balanced', random_state=42))
])

# Wrap the pipeline with the AdaptiveThresholdWrapper
class AdaptiveThresholdWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator=None):
        self.estimator = estimator

    def _get_oof_proba(self, X, y, n_splits=3):
        if not hasattr(self.estimator, 'predict_proba'):
            raise AttributeError("Estimator must support predict_proba")
            
        oof_proba = cross_val_predict(
            self.estimator, 
            X, 
            y, 
            cv=n_splits,
            method='predict_proba'
        )
        
        if oof_proba.ndim == 2 and oof_proba.shape[1] == 2:
            return oof_proba[:, 1]
        else:
            return oof_proba

    def _tune_threshold(self, oof_proba, y):
        from sklearn.metrics import f1_score
        thresholds = np.linspace(0.1, 0.9, 90)
        best_threshold = 0.5
        best_score = -1
        for thresh in thresholds:
            preds = (oof_proba >= thresh).astype(int)
            score = f1_score(y, preds, average='weighted', zero_division=0)
            if score > best_score:
                best_score = score
                best_threshold = thresh
                
        return best_threshold

    def fit(self, X, y):
        oof_proba = self._get_oof_proba(X, y, n_splits=3)
        self.threshold_ = self._tune_threshold(oof_proba, y)
        self.estimator.fit(X, y)
        return self

    def predict_proba(self, X):
        proba = self.estimator.predict_proba(X)
        return proba

    def predict(self, X):
        proba = self.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] == 2:
            pos_proba = proba[:, 1]
        else:
            pos_proba = proba
            
        preds = (pos_proba >= self.threshold_).astype(int)
        return preds

    def get_params(self, deep=True):
        return {'estimator': self.estimator}

    def set_params(self, **params):
        if 'estimator' in params:
            self.estimator = params['estimator']
        return self

# Assign the wrapper to the model variable
model = AdaptiveThresholdWrapper(estimator=base_pipeline)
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
if len(y) != 845 or _guard_counts != [283, 562]:
    raise RuntimeError(
        "ZMIANA ZADANIA: po wczytaniu danych jest " + str(len(y)) + " wierszy i liczności klas "
        + str(_guard_counts) + ", a dane wejściowe mają 845 wierszy i liczności [283, 562]. "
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
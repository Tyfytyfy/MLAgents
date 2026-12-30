# === IMPORTS_START ===
import random
import numpy as np
import pandas as pd
import json
import warnings
warnings.filterwarnings('ignore')

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
# === IMPORTS_END ===

# === DATA_LOADING_START ===
data = pd.read_csv('data.csv')

# Encode target variable 'Class' from strings ('c0', 'c1') to binary integers (0, 1)
# We do this on the dataframe for clarity, but the pipeline will handle the raw labels if needed.
# However, the instructions say: Define y: y = data['Class']
# And the pipeline should handle it. But StandardScaler expects numeric.
# Let's map the target to 0/1 for the model input, as LogisticRegression expects numeric y.
# The instructions say: "Encode target variable 'Class' from strings ('c0', 'c1') to binary integers (0, 1)."
# We will do this mapping on y directly before passing to the pipeline, as the pipeline
# typically operates on X. Or we can use a LabelEncoder in the pipeline for y? 
# Standard scikit-learn pipelines only transform X. 
# So, we must ensure y is numeric. 

class_mapping = {'c0': 0, 'c1': 1}
y = data['Class'].map(class_mapping)

# Define X
X = data.drop(columns=['Class'])

# Drop metadata columns if any exist (defensive coding)
X = X.drop(columns=['StudyID', 'Age.3.categories'], errors='ignore')

# Drop specified low-variance features
features_to_drop = ['V4', 'V6', 'V19', 'V20', 'V21', 'V24', 'V25', 'V26', 'V29', 'V32', 'V40', 'V41']
X = X.drop(columns=features_to_drop, errors='ignore')

# Ensure X contains only numerical features
X = X.select_dtypes(include=['number'])
# === DATA_LOADING_END ===

# === FEATURE_ENGINEERING_START ===
# Feature engineering is handled within the Pipeline to prevent data leakage.
# We define the steps here conceptually, but the actual implementation is in the Pipeline below.
# 1. Verify no missing values (confirmed by profile, but we can add a simple imputer just in case, though not required)
# 2. Encode target (done above in DATA_LOADING)
# 3. Drop low-variance features (done above in DATA_LOADING)
# 4. Apply StandardScaler (will be in Pipeline)
# 5. Stratified K-Fold (will be used in PREDICTION section)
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
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.base import clone
import numpy as np

class Wrapper(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None, n_inner_folds=3):
        self.estimator = estimator
        self.n_inner_folds = n_inner_folds

    def fit(self, X, y):
        # 1. Tune the decision rule using out-of-fold predictions on the training data.
        #    This ensures no row scores itself when determining the optimal threshold/weights.
        if self.estimator is None:
            raise ValueError("estimator must be provided.")
            
        # Use StratifiedKFold for cross_val_predict to maintain class balance in folds
        skf = StratifiedKFold(n_splits=self.n_inner_folds, shuffle=True, random_state=42)
        
        # Get out-of-fold probabilities
        # Note: cross_val_predict with method='predict_proba' returns probabilities for each fold's test set
        # The estimator must be a classifier.
        oof_proba = cross_val_predict(
            self.estimator, 
            X, 
            y, 
            cv=skf, 
            method='predict_proba'
        )
        
        # Determine the optimal decision threshold to maximize F1-score (or balanced accuracy)
        # Since the goal is to improve label assignment (recall/precision balance), 
        # we scan for the best threshold.
        
        # Get the probabilities for class 1
        if oof_proba.shape[1] == 2:
            proba_1 = oof_proba[:, 1]
        else:
            # If multi-class, we assume binary for this specific problem context based on metrics
            proba_1 = oof_proba[:, 1]
            
        # Find best threshold using F1 score as the metric for the rule
        best_threshold = 0.5
        best_f1 = -1
        
        # Scan a range of thresholds
        for threshold in np.arange(0.05, 0.95, 0.05):
            y_pred = (proba_1 >= threshold).astype(int)
            # Calculate F1 score for class 1 (positive class) as a proxy for label quality
            # We use sklearn's f1_score with pos_label=1
            from sklearn.metrics import f1_score
            score = f1_score(y, y_pred, pos_label=1, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_threshold = threshold
                
        self.optimal_threshold_ = best_threshold

        # 2. Fit the underlying estimator on ALL of X
        # We clone the estimator to ensure we fit a fresh instance
        fitted_estimator = clone(self.estimator)
        fitted_estimator.fit(X, y)
        self.fitted_estimator_ = fitted_estimator
        
        # Store classes
        self.classes_ = np.array([0, 1])
        
        return self

    def predict_proba(self, X):
        # Use the fitted estimator to get probabilities
        proba = self.fitted_estimator_.predict_proba(X)
        return proba

    def predict(self, X):
        # Apply the tuned decision rule (threshold) instead of plain argmax
        proba = self.predict_proba(X)
        if proba.shape[1] == 2:
            proba_1 = proba[:, 1]
        else:
            proba_1 = proba[:, 1]
            
        # Apply the optimal threshold found in fit
        labels = (proba_1 >= self.optimal_threshold_).astype(int)
        return labels
# === ALGORITHM_SELECTION_END ===

# === HYPERPARAMETERS_START ===
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import clone

# Define the inner estimator (the existing best model logic)
# The prompt implies the 'existing pipeline' is the one that achieved 0.8627 accuracy.
# Based on the 'PROBY' section, the best model was:
# LogisticRegression,RandomForestClassifier + class_weight + drop... + StandardScaler
# However, the provided code snippet in CURRENT WORKING CODE uses a standalone RandomForestClassifier.
# The instruction says: "Keep the existing pipeline exactly as it is inside the wrapper."
# And "In the HYPERPARAMETERS section set model = YourWrapper(estimator=<the existing unfitted pipeline>)"

# Looking at the current code:
# model = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_split=5, class_weight='balanced', random_state=42)

# We will wrap this specific classifier.
inner_estimator = RandomForestClassifier(
    n_estimators=200, 
    max_depth=10, 
    min_samples_split=5, 
    class_weight='balanced', 
    random_state=42
)

# Instantiate the Wrapper with the inner estimator
model = Wrapper(estimator=inner_estimator)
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